"""Resumable multi-source Zarr data cube exporter (Grid-30, Grid-10, and Temporal)."""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import zarr
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import box

from dcfp.gee import (
    ALPHAEARTH_COLLECTION,
    COP_DEM_COLLECTION,
    DYNAMIC_WORLD_COLLECTION,
    ERA5_COLLECTION,
    JRC_GSW_IMAGE,
    LANDSAT_8_COLLECTION,
    LANDSAT_9_COLLECTION,
    OPEN_BUILDINGS_TEMPORAL_COLLECTION,
    SENTINEL_1_COLLECTION,
    SENTINEL_2_COLLECTION,
    VIIRS_DNB_MONTHLY_COLLECTION,
    WORLDCOVER_COLLECTION,
    SourceDataUnavailable,
    compute_pixels_array,
    gee_get_info,
    init_gee,
    require_gee,
    tetens_vpd_kpa,
    utm_chip_grid,
)
from dcfp.sampling import make_dc_exclusion_mask, sample_background_chips

logger = logging.getLogger(__name__)

INVENTORY_DIR = Path(__file__).resolve().parents[2] / "inventory"

GRID30_SURF_NAMES = [
    "sr_b2", "sr_b3", "sr_b4", "sr_b5", "sr_b6", "sr_b7",
    "ndvi", "ndbi", "ndmi", "albedo",
    "s1_vv", "s1_vh",
    "dem_m", "wc_built", "wc_veg", "ob_height_m",
]

GRID30_MET_NAMES = [
    "era5_t2m_c", "era5_td2m_c", "era5_vpd_kpa", "era5_solar_wm2",
    "era5_u10", "era5_v10", "sin_doy", "cos_doy",
]


def _chip_bounds_polygon(meta: dict[str, Any]) -> Any:
    return box(meta["xmin"], meta["ymin"], meta["xmax"], meta["ymax"])


def _rasterize_parcel(gdf: gpd.GeoDataFrame, meta: dict[str, Any], value: int = 1) -> np.ndarray:
    if gdf.empty:
        return np.zeros((meta["size_px"], meta["size_px"]), dtype=np.uint8)
    proj = gdf.to_crs(meta["crs"])
    clip_box = _chip_bounds_polygon(meta)
    geoms = [g for g in proj.geometry if g is not None and not g.is_empty and g.intersects(clip_box)]
    if not geoms:
        return np.zeros((meta["size_px"], meta["size_px"]), dtype=np.uint8)
    tr = from_bounds(meta["xmin"], meta["ymin"], meta["xmax"], meta["ymax"], meta["size_px"], meta["size_px"])
    return rasterize([(g, value) for g in geoms], out_shape=(meta["size_px"], meta["size_px"]), transform=tr, fill=0, dtype="uint8")


def _landsat_composite_for_window(geom: Any, start_date: str, end_date: str) -> tuple[Any, dict[str, float]]:
    """Build median clear Landsat 8/9 SR + LST + optical indices + ERA5 mean meteorology."""
    ee = require_gee()

    def _prep(img: Any) -> Any:
        qa = img.select("QA_PIXEL").bitwiseAnd(0xBF).eq(0)
        lst_c = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("lst_c")
        sr = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2).clamp(0.0, 1.0)
        ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("ndvi")
        ndbi = sr.normalizedDifference(["SR_B6", "SR_B5"]).rename("ndbi")
        ndmi = sr.normalizedDifference(["SR_B5", "SR_B7"]).rename("ndmi")
        albedo = (
            sr.select("SR_B2").multiply(0.356)
            .add(sr.select("SR_B4").multiply(0.130))
            .add(sr.select("SR_B5").multiply(0.373))
            .add(sr.select("SR_B6").multiply(0.085))
            .add(sr.select("SR_B7").multiply(0.072))
            .subtract(0.0018)
            .rename("albedo")
        )
        valid = qa.And(lst_c.gt(-10.0)).And(lst_c.lt(85.0))
        sr_renamed = sr.rename(["sr_b2", "sr_b3", "sr_b4", "sr_b5", "sr_b6", "sr_b7"])
        return ee.Image.cat([sr_renamed, ndvi, ndbi, ndmi, albedo, lst_c]).updateMask(valid)

    l8 = ee.ImageCollection(LANDSAT_8_COLLECTION).filterBounds(geom).filterDate(start_date, end_date).map(_prep)
    l9 = ee.ImageCollection(LANDSAT_9_COLLECTION).filterBounds(geom).filterDate(start_date, end_date).map(_prep)
    ls_med = l8.merge(l9).median()

    # Mean Landsat-overpass meteorology (~05:00 UTC = 10:30 IST)
    era5 = (
        ee.ImageCollection(ERA5_COLLECTION)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.calendarRange(4, 6, "hour"))
        .select([
            "temperature_2m", "dewpoint_temperature_2m",
            "surface_solar_radiation_downwards_hourly",
            "u_component_of_wind_10m", "v_component_of_wind_10m",
        ])
        .mean()
    )
    era5_stats = gee_get_info(
        era5.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom.buffer(5000), scale=11132, maxPixels=1e6),
        context="era5_window_mean",
    ) or {}

    t2m_c = float(era5_stats["temperature_2m"]) - 273.15 if era5_stats.get("temperature_2m") is not None else 28.0
    td2m_c = float(era5_stats["dewpoint_temperature_2m"]) - 273.15 if era5_stats.get("dewpoint_temperature_2m") is not None else 18.0
    vpd = tetens_vpd_kpa(t2m_c, td2m_c) or 1.5
    solar = float(era5_stats["surface_solar_radiation_downwards_hourly"]) / 3600.0 if era5_stats.get("surface_solar_radiation_downwards_hourly") is not None else 550.0
    u10 = float(era5_stats["u_component_of_wind_10m"]) if era5_stats.get("u_component_of_wind_10m") is not None else 0.0
    v10 = float(era5_stats["v_component_of_wind_10m"]) if era5_stats.get("v_component_of_wind_10m") is not None else 0.0

    mid_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    doy = mid_dt.timetuple().tm_yday
    met_vec = np.array([
        t2m_c, td2m_c, vpd, solar, u10, v10,
        math.sin(2.0 * math.pi * doy / 365.25),
        math.cos(2.0 * math.pi * doy / 365.25),
    ], dtype=np.float32)
    return ls_med, met_vec


def _static_stack_ee(geom: Any, year: int = 2023) -> Any:
    ee = require_gee()
    s1 = (
        ee.ImageCollection(SENTINEL_1_COLLECTION)
        .filterBounds(geom)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select(["VV", "VH"], ["s1_vv", "s1_vh"])
        .median()
    )
    dem = ee.ImageCollection(COP_DEM_COLLECTION).filterBounds(geom).mosaic().select("DEM").rename("dem_m")
    wc = ee.ImageCollection(WORLDCOVER_COLLECTION).first().select("Map")
    wc_built = wc.eq(50).toFloat().rename("wc_built")
    wc_veg = wc.eq(10).Or(wc.eq(20)).Or(wc.eq(30)).Or(wc.eq(40)).toFloat().rename("wc_veg")
    jrc_water = ee.Image(JRC_GSW_IMAGE).select("occurrence").unmask(0).lt(10).And(wc.neq(80)).rename("non_water")

    ob_year = min(2023, max(2016, year))
    ob = (
        ee.ImageCollection(OPEN_BUILDINGS_TEMPORAL_COLLECTION)
        .filterBounds(geom)
        .filterDate(f"{ob_year}-01-01", f"{ob_year + 1}-01-01")
        .mosaic()
        .select("building_height")
        .unmask(0.0)
        .rename("ob_height_m")
    )
    return ee.Image.cat([s1, dem, wc_built, wc_veg, ob, jrc_water])


def _assemble_chip_targets(mode: str) -> gpd.GeoDataFrame:
    dc_gdf = gpd.read_file(INVENTORY_DIR / "dc_india.geojson")
    neg_gdf = gpd.read_file(INVENTORY_DIR / "hard_negatives_india.geojson")
    ctrl_gdf = gpd.read_file(INVENTORY_DIR / "controls_india.geojson")

    dc_rows = dc_gdf[["site_id", "metro", "latitude", "longitude", "geometry"]].rename(columns={"site_id": "chip_id"}).copy()
    dc_rows["population"] = "dc"

    neg_rows = neg_gdf[["neg_id", "metro", "latitude", "longitude", "geometry"]].rename(columns={"neg_id": "chip_id"}).copy()
    neg_rows["population"] = "hard_negative"

    ctrl_rows = ctrl_gdf[["control_id", "metro", "latitude", "longitude", "geometry"]].rename(columns={"control_id": "chip_id"}).copy()
    ctrl_rows["population"] = "control"

    if mode == "dev":
        # Balanced ~20-chip subset across 3 metros for rapid local Mac smoke verification
        dev_metros = ("Mumbai_MMR", "Chennai", "Delhi_NCR")
        dc_sub = dc_rows[dc_rows["metro"].isin(dev_metros)].groupby("metro").head(2)
        neg_sub = neg_rows[neg_rows["metro"].isin(dev_metros)].groupby("metro").head(2)
        ctrl_sub = ctrl_rows[ctrl_rows["metro"].isin(dev_metros)].groupby("metro").head(1)
        bg_sub = sample_background_chips(
            dc_gdf,
            n_per_metro=3,
            metros={m: c for m, c in zip(dev_metros, [(19.12, 72.97), (13.03, 80.21), (28.56, 77.33)])},
            seed=42,
        )
        all_rows = [dc_sub, neg_sub, ctrl_sub, bg_sub[["chip_id", "metro", "latitude", "longitude", "geometry", "population"]]]
    elif mode == "medium":
        bg_med = sample_background_chips(dc_gdf, n_per_metro=50, seed=42)
        all_rows = [dc_rows, neg_rows, ctrl_rows, bg_med[["chip_id", "metro", "latitude", "longitude", "geometry", "population"]]]
    else:
        bg_full = sample_background_chips(dc_gdf, n_per_metro=500, seed=42)
        all_rows = [dc_rows, neg_rows, ctrl_rows, bg_full[["chip_id", "metro", "latitude", "longitude", "geometry", "population"]]]

    combined = gpd.GeoDataFrame(
        pd.concat(all_rows, ignore_index=True),
        geometry="geometry",
        crs="EPSG:4326",
    )
    return combined.reset_index(drop=True)


def export_grid30(
    output_dir: Path,
    mode: str = "dev",
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    size_px: int = 128,
    scale_m: float = 30.0,
    workers: int = 1,
) -> Path:
    """Export Grid-30 Zarr store (`grid30.zarr`) for Module A counterfactual modelling."""
    ee = require_gee()
    targets = _assemble_chip_targets(mode)
    dc_gdf = gpd.read_file(INVENTORY_DIR / "dc_india.geojson")
    neg_gdf = gpd.read_file(INVENTORY_DIR / "hard_negatives_india.geojson")

    zarr_path = output_dir / "grid30.zarr"
    output_dir.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(zarr_path), mode="a")

    n_total = len(targets)
    if "chip_id" not in root:
        root.create_dataset("chip_id", shape=(n_total,), dtype="U48", fill_value="")
        root.create_dataset("population", shape=(n_total,), dtype="U16", fill_value="")
        root.create_dataset("metro", shape=(n_total,), dtype="U24", fill_value="")
        root.create_dataset("latlon", shape=(n_total, 2), dtype="float32", fill_value=0.0)
        root.create_dataset("surf", shape=(n_total, len(GRID30_SURF_NAMES), size_px, size_px), chunks=(1, len(GRID30_SURF_NAMES), size_px, size_px), dtype="float32", fill_value=np.nan)
        root.create_dataset("lst_c", shape=(n_total, size_px, size_px), chunks=(1, size_px, size_px), dtype="float32", fill_value=np.nan)
        root.create_dataset("valid_mask", shape=(n_total, size_px, size_px), chunks=(1, size_px, size_px), dtype="bool", fill_value=False)
        root.create_dataset("dc_exclusion_mask", shape=(n_total, size_px, size_px), chunks=(1, size_px, size_px), dtype="bool", fill_value=False)
        root.create_dataset("parcel_mask", shape=(n_total, size_px, size_px), chunks=(1, size_px, size_px), dtype="uint8", fill_value=0)
        root.create_dataset("met", shape=(n_total, len(GRID30_MET_NAMES)), dtype="float32", fill_value=0.0)
        root.attrs["surf_channels"] = GRID30_SURF_NAMES
        root.attrs["met_features"] = GRID30_MET_NAMES
        root.attrs["scale_m"] = scale_m

    existing = {str(x) for x in root["chip_id"][:] if str(x)}
    write_lock = threading.Lock()
    todo = [(idx, row) for idx, row in targets.iterrows() if str(row["chip_id"]) not in existing]

    def _export_one_grid30(item: tuple[int, Any]) -> None:
        idx, row = item
        cid = str(row["chip_id"])
        lat, lon = float(row["latitude"]), float(row["longitude"])
        logger.info("[grid30 %d/%d] %s (%s, %.4f, %.4f)", idx + 1, n_total, cid, row["population"], lat, lon)
        try:
            grid, meta = utm_chip_grid(lat, lon, size_px=size_px, scale_m=scale_m)
            pt_geom = ee.Geometry.Point([lon, lat]).buffer(0.5 * size_px * scale_m * 1.5)
            ls_img, met_vec = _landsat_composite_for_window(pt_geom, start_date, end_date)
            st_img = _static_stack_ee(pt_geom, year=2023)
            full_img = ee.Image.cat([ls_img, st_img])

            bands = GRID30_SURF_NAMES + ["lst_c", "non_water"]
            arr = compute_pixels_array(full_img, bands, grid, dtype=np.float32)
            surf = arr[: len(GRID30_SURF_NAMES)]
            lst_c = arr[len(GRID30_SURF_NAMES)]
            non_water = arr[len(GRID30_SURF_NAMES) + 1] > 0.5
            valid_mask = np.isfinite(lst_c) & (lst_c > -10.0) & (lst_c < 85.0) & non_water

            tr = from_bounds(meta["xmin"], meta["ymin"], meta["xmax"], meta["ymax"], size_px, size_px)
            excl_mask = make_dc_exclusion_mask(tr, meta["crs"], (size_px, size_px), dc_gdf, buffer_m=2000.0)
            if row["population"] == "dc":
                parcel_mask = _rasterize_parcel(dc_gdf[dc_gdf["site_id"] == cid], meta, value=2)
            elif row["population"] == "hard_negative":
                parcel_mask = _rasterize_parcel(neg_gdf[neg_gdf["neg_id"] == cid], meta, value=1)
            else:
                parcel_mask = np.zeros((size_px, size_px), dtype=np.uint8)

            with write_lock:
                root["chip_id"][idx] = cid
                root["population"][idx] = str(row["population"])
                root["metro"][idx] = str(row["metro"])
                root["latlon"][idx] = np.array([lat, lon], dtype=np.float32)
                root["surf"][idx] = surf
                root["lst_c"][idx] = lst_c
                root["valid_mask"][idx] = valid_mask
                root["dc_exclusion_mask"][idx] = excl_mask
                root["parcel_mask"][idx] = parcel_mask
                root["met"][idx] = met_vec
        except SourceDataUnavailable as exc:
            logger.error("[grid30] Skipping %s: %s", cid, exc)

    if workers > 1 and len(todo) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_export_one_grid30, todo))
    else:
        for item in todo:
            _export_one_grid30(item)

    logger.info("Grid-30 Zarr export finished -> %s", zarr_path)
    return zarr_path


def export_grid10(
    output_dir: Path,
    mode: str = "dev",
    year: int = 2023,
    size_px: int = 256,
    scale_m: float = 10.0,
    workers: int = 1,
) -> Path:
    """Export Grid-10 Zarr store (`grid10.zarr`) for Module B detection & segmentation."""
    ee = require_gee()
    dc_gdf = gpd.read_file(INVENTORY_DIR / "dc_india.geojson")
    neg_gdf = gpd.read_file(INVENTORY_DIR / "hard_negatives_india.geojson")
    sub_gdf = gpd.read_file(INVENTORY_DIR / "substations_india.geojson")

    dc_rows = dc_gdf[["site_id", "metro", "latitude", "longitude", "geometry"]].rename(columns={"site_id": "chip_id"})
    dc_rows["population"] = "dc"
    neg_rows = neg_gdf[["neg_id", "metro", "latitude", "longitude", "geometry"]].rename(columns={"neg_id": "chip_id"})
    neg_rows["population"] = "hard_negative"

    if mode == "dev":
        targets = pd.concat([dc_rows.head(4), neg_rows.head(4)], ignore_index=True)
    elif mode == "medium":
        bg_rows = sample_background_chips(dc_gdf, n_per_metro=5, seed=101)[["chip_id", "metro", "latitude", "longitude", "geometry", "population"]]
        targets = pd.concat([dc_rows, neg_rows.head(120), bg_rows], ignore_index=True)
    else:
        bg_rows = sample_background_chips(dc_gdf, n_per_metro=60, seed=101)[["chip_id", "metro", "latitude", "longitude", "geometry", "population"]]
        targets = pd.concat([dc_rows, neg_rows, bg_rows], ignore_index=True)
    targets = gpd.GeoDataFrame(targets, geometry="geometry", crs="EPSG:4326").reset_index(drop=True)

    zarr_path = output_dir / "grid10.zarr"
    output_dir.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(zarr_path), mode="a")

    s2_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    dw_bands = ["water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice"]
    ae_bands = [f"A{i:02d}" for i in range(64)]

    n_total = len(targets)
    if "chip_id" not in root:
        root.create_dataset("chip_id", shape=(n_total,), dtype="U48", fill_value="")
        root.create_dataset("population", shape=(n_total,), dtype="U16", fill_value="")
        root.create_dataset("metro", shape=(n_total,), dtype="U24", fill_value="")
        root.create_dataset("s2", shape=(n_total, 10, size_px, size_px), chunks=(1, 10, size_px, size_px), dtype="float32", fill_value=np.nan)
        root.create_dataset("s1", shape=(n_total, 2, size_px, size_px), chunks=(1, 2, size_px, size_px), dtype="float32", fill_value=np.nan)
        root.create_dataset("dynamic_world", shape=(n_total, 9, size_px, size_px), chunks=(1, 9, size_px, size_px), dtype="float32", fill_value=np.nan)
        root.create_dataset("ob_height", shape=(n_total, 2, size_px, size_px), chunks=(1, 2, size_px, size_px), dtype="float32", fill_value=0.0)
        root.create_dataset("alphaearth", shape=(n_total, 64, size_px, size_px), chunks=(1, 64, size_px, size_px), dtype="float16", fill_value=np.nan)
        root.create_dataset("aux", shape=(n_total, 3, size_px, size_px), chunks=(1, 3, size_px, size_px), dtype="float32", fill_value=0.0)
        root.create_dataset("label", shape=(n_total, size_px, size_px), chunks=(1, size_px, size_px), dtype="uint8", fill_value=0)

    sub_m = sub_gdf.to_crs("EPSG:3857") if not sub_gdf.empty else None
    existing = {str(x) for x in root["chip_id"][:] if str(x)}
    write_lock = threading.Lock()
    todo = [(idx, row) for idx, row in targets.iterrows() if str(row["chip_id"]) not in existing]

    def _export_one_grid10(item: tuple[int, Any]) -> None:
        idx, row = item
        cid = str(row["chip_id"])
        lat, lon = float(row["latitude"]), float(row["longitude"])
        logger.info("[grid10 %d/%d] %s (%s)", idx + 1, n_total, cid, row["population"])
        try:
            grid, meta = utm_chip_grid(lat, lon, size_px=size_px, scale_m=scale_m)
            geom = ee.Geometry.Point([lon, lat]).buffer(0.5 * size_px * scale_m * 1.5)
            start, end = f"{year}-01-01", f"{year + 1}-01-01"

            def _mask_s2(img: Any) -> Any:
                scl = img.select("SCL")
                ok = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(7))
                return img.select(s2_bands).multiply(0.0001).clamp(0.0, 1.0).updateMask(ok)

            s2 = ee.ImageCollection(SENTINEL_2_COLLECTION).filterBounds(geom).filterDate(start, end).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)).map(_mask_s2).median()
            s1 = ee.ImageCollection(SENTINEL_1_COLLECTION).filterBounds(geom).filterDate(start, end).filter(ee.Filter.eq("instrumentMode", "IW")).select(["VV", "VH"]).median()
            dw = ee.ImageCollection(DYNAMIC_WORLD_COLLECTION).filterBounds(geom).filterDate(start, end).select(dw_bands).mean()
            ob = ee.ImageCollection(OPEN_BUILDINGS_TEMPORAL_COLLECTION).filterBounds(geom).filterDate(start, end).mosaic().select(["building_presence", "building_height"]).unmask(0.0)
            ls_lst = (
                ee.ImageCollection(LANDSAT_8_COLLECTION)
                .merge(ee.ImageCollection(LANDSAT_9_COLLECTION))
                .filterBounds(geom)
                .filterDate(start, end)
                .map(lambda img: img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).updateMask(img.select("QA_PIXEL").bitwiseAnd(0xBF).eq(0)))
                .median()
                .rename("landsat_lst_c")
            )
            ntl = ee.ImageCollection(VIIRS_DNB_MONTHLY_COLLECTION).filterBounds(geom).filterDate(start, end).select("avg_rad").median().rename("viirs_dnb_rad")

            core_img = ee.Image.cat([s2, s1, dw, ob, ls_lst, ntl])
            core_bands = s2_bands + ["VV", "VH"] + dw_bands + ["building_presence", "building_height", "landsat_lst_c", "viirs_dnb_rad"]
            core_arr = compute_pixels_array(core_img, core_bands, grid, dtype=np.float32)

            # Separate computePixels call for 64-band AlphaEarth embeddings to stay well below payload cap
            ae_img = ee.ImageCollection(ALPHAEARTH_COLLECTION).filterBounds(geom).filterDate(start, end).mosaic().select(ae_bands)
            ae_arr = compute_pixels_array(ae_img, ae_bands, grid, dtype=np.float16)

            # Substation distance feature (log1p meters from chip center)
            if sub_m is not None and not sub_m.empty:
                pt_m = gpd.GeoSeries([row.geometry.centroid], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
                d_sub = float(sub_m.geometry.distance(pt_m).min())
            else:
                d_sub = 10000.0
            dist_band = np.full((1, size_px, size_px), math.log1p(d_sub), dtype=np.float32)

            # 3-class pixel mask: 0=other, 1=hard_negative, 2=dc
            neg_mask = _rasterize_parcel(neg_gdf, meta, value=1)
            dc_mask = _rasterize_parcel(dc_gdf, meta, value=2)
            label = np.where(dc_mask == 2, 2, neg_mask).astype(np.uint8)

            with write_lock:
                root["chip_id"][idx] = cid
                root["population"][idx] = str(row["population"])
                root["metro"][idx] = str(row["metro"])
                root["s2"][idx] = core_arr[:10]
                root["s1"][idx] = core_arr[10:12]
                root["dynamic_world"][idx] = core_arr[12:21]
                root["ob_height"][idx] = core_arr[21:23]
                root["aux"][idx] = np.concatenate([core_arr[23:25], dist_band], axis=0)
                root["alphaearth"][idx] = ae_arr
                root["label"][idx] = label
        except SourceDataUnavailable as exc:
            logger.error("[grid10] Skipping %s: %s", cid, exc)

    if workers > 1 and len(todo) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_export_one_grid10, todo))
    else:
        for item in todo:
            _export_one_grid10(item)

    logger.info("Grid-10 Zarr export finished -> %s", zarr_path)
    return zarr_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Export multi-source Zarr data cubes from GEE")
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--grid", choices=("grid30", "grid10"), required=True)
    e.add_argument("--mode", choices=("dev", "medium", "full"), default="dev")
    e.add_argument("--output-dir", default="data/dev_cube")
    e.add_argument("--ee-project", default=None)
    e.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if not init_gee(project_id=args.ee_project):
        raise SystemExit("Google Earth Engine initialization failed.")
    out_dir = Path(args.output_dir)
    if args.grid == "grid30":
        export_grid30(out_dir, mode=args.mode, workers=args.workers)
    else:
        export_grid10(out_dir, mode=args.mode, workers=args.workers)


if __name__ == "__main__":
    main()
