import geopandas as gpd
import pandas as pd
from rasterio.transform import from_bounds
from shapely.geometry import Point

from dcfp.sampling import (
    assign_metro,
    haversine_km,
    lomo_splits,
    make_dc_exclusion_mask,
    sample_background_chips,
    spatial_block_splits,
)


def test_background_sampling_excludes_dc_radius():
    dc = gpd.GeoDataFrame(
        [{"site_id": "dc1", "latitude": 19.12, "longitude": 72.97, "geometry": Point(72.97, 19.12)}],
        geometry="geometry",
        crs="EPSG:4326",
    )
    bg = sample_background_chips(dc, n_per_metro=30, radius_km=10.0, exclude_m=2000.0, metros={"Mumbai_MMR": (19.12, 72.97)}, seed=7)
    assert len(bg) == 30
    dists_m = [haversine_km(r["latitude"], r["longitude"], 19.12, 72.97) * 1000.0 for _, r in bg.iterrows()]
    assert min(dists_m) >= 1950.0  # within spherical vs WebMercator tolerance


def test_exclusion_mask_and_lomo_disjoint():
    dc = gpd.GeoDataFrame(
        [{"site_id": "dc1", "geometry": Point(72.97, 19.12)}],
        geometry="geometry",
        crs="EPSG:4326",
    ).to_crs("EPSG:32643")
    cx, cy = dc.geometry.iloc[0].x, dc.geometry.iloc[0].y
    tr = from_bounds(cx - 3000, cy - 3000, cx + 3000, cy + 3000, 100, 100)
    mask = make_dc_exclusion_mask(tr, "EPSG:32643", (100, 100), dc.to_crs("EPSG:4326"), buffer_m=2000.0)
    assert not mask[50, 50]  # center within 2 km of DC is masked (False)
    assert mask[0, 0]       # corner (~4.2 km away) is safe (True)

    assert assign_metro(18.996, 73.113) == "Mumbai_MMR"
    assert assign_metro(28.552, 77.483) == "Delhi_NCR"

    df = pd.DataFrame({"metro": ["Mumbai_MMR", "Mumbai_MMR", "Chennai", "Delhi_NCR"]})
    for fold_name, tr_idx, va_idx in lomo_splits(df):
        assert set(df.iloc[tr_idx]["metro"]).isdisjoint(set(df.iloc[va_idx]["metro"]))
        assert set(df.iloc[va_idx]["metro"]) == {fold_name}


def test_spatial_block_splits_disjoint_blocks():
    # 12 grid blocks spaced ~15 km apart across 2 metros -> 3 folds should be non-empty and block-disjoint
    rows = []
    for m, lat0, lon0 in [("Mumbai_MMR", 19.0, 72.8), ("Chennai", 13.0, 80.1)]:
        for i in range(6):
            for rep in range(2):
                rows.append({"metro": m, "lat": lat0 + i * 0.15, "lon": lon0 + rep * 0.001})
    df = pd.DataFrame(rows)
    seen_val = []
    for fold_name, tr_idx, va_idx in spatial_block_splits(df, n_splits=3, block_km=8.0, seed=42):
        assert fold_name.startswith("fold_")
        assert len(set(tr_idx) & set(va_idx)) == 0
        seen_val.extend(va_idx.tolist())
    assert sorted(seen_val) == list(range(len(df)))
