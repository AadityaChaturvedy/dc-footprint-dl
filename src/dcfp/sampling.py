"""Spatial metro grouping, DC-excluded background chip sampling, and LOMO CV splits."""

from __future__ import annotations

import math
from typing import Any, Iterator

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from shapely.geometry import Point

# Canonical metro clusters so adjacent suburbs never leak across LOMO CV folds
METRO_CENTERS: dict[str, tuple[float, float]] = {
    "Mumbai_MMR": (19.12, 72.97),      # Mumbai, Navi Mumbai, Thane, Panvel, Kalyan
    "Delhi_NCR": (28.56, 77.33),       # Delhi, New Delhi, Noida, Greater Noida, Gurgaon/Gurugram
    "Chennai": (13.03, 80.21),
    "Bengaluru": (12.97, 77.64),
    "Hyderabad": (17.43, 78.37),
    "Kolkata": (22.58, 88.42),
    "Pune": (18.59, 73.80),
    "Ahmedabad": (23.10, 72.60),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def assign_metro(lat: float, lon: float, max_dist_km: float = 75.0) -> str:
    """Assign coordinate to nearest Indian metro cluster, or `Tier2_Other`."""
    best_name = "Tier2_Other"
    best_dist = float("inf")
    for name, (mlat, mlon) in METRO_CENTERS.items():
        d = haversine_km(lat, lon, mlat, mlon)
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name if best_dist <= max_dist_km else "Tier2_Other"


def sample_background_chips(
    dc_gdf: gpd.GeoDataFrame,
    n_per_metro: int = 160,
    radius_km: float = 25.0,
    exclude_m: float = 2000.0,
    metros: dict[str, tuple[float, float]] | None = None,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    """Sample non-DC background chip centres at least `exclude_m` away from all DCs."""
    rng = np.random.default_rng(seed)
    metro_map = metros or METRO_CENTERS

    dc_metric = dc_gdf.to_crs("EPSG:3857")
    dc_union = dc_metric.geometry.buffer(exclude_m).union_all()

    rows = []
    for metro_name, (mlat, mlon) in metro_map.items():
        # Approximate 1 deg lat = 111.32 km, 1 deg lon = 111.32 * cos(lat) km
        km_per_deg_lat = 111.32
        km_per_deg_lon = 111.32 * math.cos(math.radians(mlat))
        accepted = 0
        attempts = 0
        max_attempts = n_per_metro * 25
        while accepted < n_per_metro and attempts < max_attempts:
            attempts += 1
            r = radius_km * math.sqrt(float(rng.random()))
            theta = 2.0 * math.pi * float(rng.random())
            dlat = (r * math.sin(theta)) / km_per_deg_lat
            dlon = (r * math.cos(theta)) / km_per_deg_lon
            clat, clon = round(mlat + dlat, 6), round(mlon + dlon, 6)
            pt_wgs = Point(clon, clat)
            pt_m = gpd.GeoSeries([pt_wgs], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
            if dc_union.contains(pt_m):
                continue
            accepted += 1
            rows.append(
                {
                    "chip_id": f"bg_{metro_name.lower()}_{accepted:04d}",
                    "population": "background",
                    "metro": metro_name,
                    "latitude": clat,
                    "longitude": clon,
                    "geometry": pt_wgs,
                }
            )

    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def make_dc_exclusion_mask(
    transform: Any,
    crs: str,
    shape: tuple[int, int],
    dc_gdf: gpd.GeoDataFrame,
    buffer_m: float = 2000.0,
) -> np.ndarray:
    """Return boolean mask (H, W) where True = safe non-DC pixel, False = within `buffer_m` of DC."""
    if dc_gdf.empty:
        return np.ones(shape, dtype=bool)
    dc_proj = dc_gdf.to_crs(crs)
    geoms = [geom.buffer(buffer_m) for geom in dc_proj.geometry if geom is not None and not geom.is_empty]
    if not geoms:
        return np.ones(shape, dtype=bool)
    inside = rasterize(
        [(g, 1) for g in geoms],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    return inside == 0


def lomo_splits(
    meta_df: pd.DataFrame,
    metro_col: str = "metro",
    min_val_rows: int = 1,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield `(held_out_metro, train_indices, val_indices)` with zero metro overlap."""
    metros = sorted(m for m in meta_df[metro_col].dropna().unique())
    idx = np.arange(len(meta_df))
    for metro in metros:
        val_mask = (meta_df[metro_col] == metro).to_numpy()
        if int(val_mask.sum()) < min_val_rows:
            continue
        train_idx = idx[~val_mask]
        val_idx = idx[val_mask]
        if len(train_idx) == 0:
            continue
        yield str(metro), train_idx, val_idx


def spatial_block_splits(
    meta_df: pd.DataFrame,
    n_splits: int = 5,
    block_km: float = 8.0,
    metro_col: str = "metro",
    lat_col: str = "lat",
    lon_col: str = "lon",
    seed: int = 42,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield `(fold_k, train_indices, val_indices)` with disjoint spatial grid blocks per metro."""
    df = meta_df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n = len(df)
    fold_ids = np.full(n, -1, dtype=int)
    deg_lat = block_km / 111.32

    for _, grp in df.groupby(metro_col, sort=True):
        blocks: dict[tuple[int, int], list[int]] = {}
        for pos, row in grp.iterrows():
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            deg_lon = block_km / (111.32 * max(0.2, math.cos(math.radians(lat))))
            key = (int(math.floor(lat / deg_lat)), int(math.floor(lon / deg_lon)))
            blocks.setdefault(key, []).append(int(pos))
        keys = list(blocks.keys())
        perm = rng.permutation(len(keys))
        for rank, k_idx in enumerate(perm):
            fold = rank % n_splits
            for pos in blocks[keys[int(k_idx)]]:
                fold_ids[pos] = fold

    idx = np.arange(n)
    for k in range(n_splits):
        val_mask = fold_ids == k
        train_idx = idx[~val_mask]
        val_idx = idx[val_mask]
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue
        yield f"fold_{k}", train_idx, val_idx
