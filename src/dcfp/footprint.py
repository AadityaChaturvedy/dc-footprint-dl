"""Five-dimension environmental footprint extractors (no arbitrary weighted composite index)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from dcfp.gee import (
    DYNAMIC_WORLD_COLLECTION,
    JRC_GSW_IMAGE,
    S5P_NO2_COLLECTION,
    SENTINEL_2_COLLECTION,
    VIIRS_DNB_MONTHLY_COLLECTION,
    gee_get_info,
    local_utm_crs,
    require_gee,
)

logger = logging.getLogger(__name__)


def extract_annual_footprint_panel(
    dc_gdf: gpd.GeoDataFrame,
    years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024),
    core_radius_m: float = 250.0,
) -> pd.DataFrame:
    """Extract annual Dynamic World LULC, S2 NDVI/NDMI, VIIRS DNB NTL, and JRC water per DC."""
    ee = require_gee()
    rows: list[dict[str, Any]] = []
    dw_coll = ee.ImageCollection(DYNAMIC_WORLD_COLLECTION)
    s2_coll = ee.ImageCollection(SENTINEL_2_COLLECTION)
    ntl_coll = ee.ImageCollection(VIIRS_DNB_MONTHLY_COLLECTION)
    jrc_occ = ee.Image(JRC_GSW_IMAGE).select("occurrence").unmask(0)

    for _, site in dc_gdf.iterrows():
        sid = str(site["site_id"])
        lat, lon = float(site["latitude"]), float(site["longitude"])
        utm_crs = local_utm_crs(lat, lon)
        core = ee.Geometry.Point([lon, lat]).buffer(core_radius_m)
        core_ha = (3.14159265 * (core_radius_m**2)) / 10000.0

        for yr in years:
            start, end = f"{yr}-01-01", f"{yr + 1}-01-01"
            dw = dw_coll.filterBounds(core).filterDate(start, end).select(["trees", "crops", "built", "water"]).mean()
            s2 = (
                s2_coll.filterBounds(core)
                .filterDate(start, end)
                .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
                .map(lambda img: img.updateMask(img.select("SCL").eq(4).Or(img.select("SCL").eq(5)).Or(img.select("SCL").eq(7))))
                .map(
                    lambda img: ee.Image.cat([
                        img.normalizedDifference(["B8", "B4"]).rename("ndvi"),
                        img.normalizedDifference(["B8A", "B12"]).rename("ndmi"),
                    ])
                )
                .median()
            )
            ntl = ntl_coll.filterBounds(core).filterDate(start, end).select("avg_rad").median().rename("ntl_rad")
            combo = ee.Image.cat([dw, s2, ntl, jrc_occ.rename("jrc_occ")])
            try:
                stats = gee_get_info(
                    combo.reduceRegion(reducer=ee.Reducer.mean(), geometry=core, scale=20, crs=utm_crs, maxPixels=1e7),
                    context=f"footprint_{sid}_{yr}",
                ) or {}
            except Exception as exc:
                logger.warning("Footprint panel failed for %s %d: %s", sid, yr, exc)
                continue

            rows.append(
                {
                    "site_id": sid,
                    "year": yr,
                    "commissioning_year": site.get("commissioning_year"),
                    "metro": site.get("metro"),
                    "it_load_mw": site.get("it_load_mw"),
                    "dw_trees_ha": round(float(stats["trees"]) * core_ha, 3) if stats.get("trees") is not None else None,
                    "dw_crops_ha": round(float(stats["crops"]) * core_ha, 3) if stats.get("crops") is not None else None,
                    "dw_built_ha": round(float(stats["built"]) * core_ha, 3) if stats.get("built") is not None else None,
                    "dw_water_ha": round(float(stats["water"]) * core_ha, 3) if stats.get("water") is not None else None,
                    "ndvi": round(float(stats["ndvi"]), 4) if stats.get("ndvi") is not None else None,
                    "ndmi": round(float(stats["ndmi"]), 4) if stats.get("ndmi") is not None else None,
                    "ntl_avg_rad": round(float(stats["ntl_rad"]), 3) if stats.get("ntl_rad") is not None else None,
                    "jrc_water_occ_pct": round(float(stats["jrc_occ"]), 2) if stats.get("jrc_occ") is not None else None,
                }
            )
    return pd.DataFrame(rows)


def extract_cluster_no2(
    hub_coords: dict[str, tuple[float, float]],
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    radius_m: float = 5000.0,
) -> pd.DataFrame:
    """Exploratory cluster-level Sentinel-5P tropospheric NO2 (~5.5 km resolution)."""
    ee = require_gee()
    no2 = (
        ee.ImageCollection(S5P_NO2_COLLECTION)
        .filterDate(start_date, end_date)
        .select("tropospheric_NO2_column_number_density")
        .mean()
    )
    rows = []
    for hub_name, (lat, lon) in hub_coords.items():
        geom = ee.Geometry.Point([lon, lat]).buffer(radius_m)
        res = gee_get_info(
            no2.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=5500, maxPixels=1e6),
            context=f"s5p_no2_{hub_name}",
        ) or {}
        val = res.get("tropospheric_NO2_column_number_density")
        rows.append(
            {
                "hub": hub_name,
                "tropospheric_no2_mol_m2": float(val) if val is not None else None,
                "note": "exploratory_cluster_5km_scale",
            }
        )
    return pd.DataFrame(rows)


def attach_aqueduct_water_stress(
    dc_gdf: gpd.GeoDataFrame,
    aqueduct_path: str | Path | None = None,
) -> gpd.GeoDataFrame:
    """Spatial join WRI Aqueduct 4.0 baseline water stress (BWS) if vector file is supplied."""
    out = dc_gdf.copy()
    if aqueduct_path is None or not Path(aqueduct_path).exists():
        out["aqueduct_bws_raw"] = None
        out["aqueduct_bws_label"] = None
        return out
    aq = gpd.read_file(aqueduct_path).to_crs(out.crs)
    cols = [c for c in ("bws_raw", "bws_label", "geometry") if c in aq.columns]
    joined = gpd.sjoin(out, aq[cols], how="left", predicate="intersects").drop(columns=["index_right"], errors="ignore")
    return joined.rename(columns={"bws_raw": "aqueduct_bws_raw", "bws_label": "aqueduct_bws_label"})


def build_site_profile_table(
    dc_gdf: gpd.GeoDataFrame,
    thermal_df: pd.DataFrame | None = None,
    annual_panel_df: pd.DataFrame | None = None,
    out_dir: str | Path = "outputs",
) -> pd.DataFrame:
    """Assemble multi-dimensional per-site footprint profile table (NO weighted composite index)."""
    base_cols = [
        c for c in (
            "site_id", "site_name", "operator", "city", "metro",
            "latitude", "longitude", "commissioning_year", "it_load_mw",
            "campus_planned_mw", "area_m2", "aqueduct_bws_raw", "aqueduct_bws_label",
        )
        if c in dc_gdf.columns
    ]
    prof = pd.DataFrame(dc_gdf[base_cols]).copy()
    if thermal_df is not None and not thermal_df.empty:
        prof = prof.merge(thermal_df, on="site_id", how="left")
    if annual_panel_df is not None and not annual_panel_df.empty:
        latest = annual_panel_df.sort_values("year").groupby("site_id").tail(1)
        keep = [c for c in ("site_id", "dw_trees_ha", "dw_built_ha", "ndvi", "ndmi", "ntl_avg_rad", "jrc_water_occ_pct") if c in latest.columns]
        prof = prof.merge(latest[keep], on="site_id", how="left")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prof.to_csv(out_path / "site_footprint_profiles.csv", index=False)
    prof.to_json(out_path / "site_footprint_profiles.json", orient="records", indent=2)
    return prof
