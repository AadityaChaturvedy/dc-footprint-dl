"""Google Earth Engine session, offline radiative/QA helpers, and computePixels array fetcher."""

from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Verified GEE Collection & Asset IDs (see REFERENCES.md)
LANDSAT_8_COLLECTION = "LANDSAT/LC08/C02/T1_L2"
LANDSAT_9_COLLECTION = "LANDSAT/LC09/C02/T1_L2"
SENTINEL_2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SENTINEL_1_COLLECTION = "COPERNICUS/S1_GRD"
ALPHAEARTH_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
DYNAMIC_WORLD_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
OPEN_BUILDINGS_TEMPORAL_COLLECTION = "GOOGLE/Research/open-buildings-temporal/v1"
OPEN_BUILDINGS_POLYGONS_COLLECTION = "GOOGLE/Research/open-buildings/v3/polygons"
ERA5_COLLECTION = "ECMWF/ERA5_LAND/HOURLY"
MODIS_TERRA_COLLECTION = "MODIS/061/MOD11A1"
MODIS_AQUA_COLLECTION = "MODIS/061/MYD11A1"
VIIRS_LST_DAY_COLLECTION = "NASA/VIIRS/002/VNP21A1D"
VIIRS_LST_NIGHT_COLLECTION = "NASA/VIIRS/002/VNP21A1N"
VIIRS_DNB_MONTHLY_COLLECTION = "NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG"
S5P_NO2_COLLECTION = "COPERNICUS/S5P/OFFL/L3_NO2"
COP_DEM_COLLECTION = "COPERNICUS/DEM/GLO30_2024_1"
WORLDCOVER_COLLECTION = "ESA/WorldCover/v200"
JRC_GSW_IMAGE = "JRC/GSW1_4/GlobalSurfaceWater"
LCZ_COLLECTION = "RUB/RUBCLIM/LCZ/global_lcz_map/latest"

_GEE_INITIALIZED = False


class SourceDataUnavailable(RuntimeError):
    """Raised when a requested Earth-observation source fails or returns empty."""


def init_gee(project_id: str | None = None) -> bool:
    """Initialize Earth Engine from `.env` or environment credentials."""
    global _GEE_INITIALIZED
    if _GEE_INITIALIZED:
        return True
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    project = project_id or os.getenv("EE_PROJECT_ID") or os.getenv("EARTHENGINE_PROJECT") or None
    try:
        import ee

        ee.Initialize(project=project) if project else ee.Initialize()
        _GEE_INITIALIZED = True
        logger.info("Google Earth Engine initialized.")
        return True
    except Exception as exc:
        _GEE_INITIALIZED = False
        logger.error("Google Earth Engine initialization failed: %s", exc)
        return False


def require_gee() -> Any:
    """Return initialized `ee` module or fail closed."""
    if not _GEE_INITIALIZED and not init_gee():
        raise SourceDataUnavailable("Google Earth Engine is not initialized.")
    import ee

    return ee


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def local_utm_crs(latitude: float, longitude: float) -> str:
    """Return WGS84 UTM EPSG string preserving metric pixel area."""
    zone = int((longitude + 180.0) // 6.0) + 1
    prefix = 326 if latitude >= 0.0 else 327
    return f"EPSG:{prefix}{zone:02d}"


def exclusive_end_date(end_date: str) -> str:
    """Convert inclusive YYYY-MM-DD end date to GEE exclusive end date (+1 day)."""
    return (datetime.strptime(end_date, "%Y-%m-%d").date() + timedelta(days=1)).isoformat()


def imd_season(month: int) -> str:
    """India Meteorological Department (IMD) four-season classification."""
    if month in (12, 1, 2):
        return "Winter_DJF"
    if month in (3, 4, 5):
        return "PreMonsoon_MAM"
    if month in (6, 7, 8, 9):
        return "Monsoon_JJAS"
    return "PostMonsoon_ON"


def landsat_st_b10_to_c(dn: np.ndarray | float) -> np.ndarray | float:
    """Convert Landsat C2 L2 `ST_B10` DN to degrees Celsius."""
    return dn * 0.00341802 + 149.0 - 273.15


def landsat_sr_scale(dn: np.ndarray | float) -> np.ndarray | float:
    """Scale Landsat C2 L2 surface reflectance DN and clamp to [0, 1]."""
    scaled = dn * 0.0000275 - 0.2
    if isinstance(scaled, np.ndarray):
        return np.clip(scaled, 0.0, 1.0)
    return max(0.0, min(1.0, float(scaled)))


def landsat_qa_clear_mask(qa_pixel: np.ndarray | int) -> np.ndarray | bool:
    """Exclude fill(0), dilated cloud(1), cirrus(2), cloud(3), shadow(4), snow(5), water(7)."""
    return (np.asarray(qa_pixel, dtype=np.int64) & 0xBF) == 0 if isinstance(qa_pixel, np.ndarray) else (int(qa_pixel) & 0xBF) == 0


def tetens_vpd_kpa(temp_c: float | None, dewpoint_c: float | None) -> float | None:
    """Tetens saturation vapor pressure deficit (kPa) from 2m air and dewpoint temp (°C)."""
    if temp_c is None or dewpoint_c is None:
        return None
    es = 0.61078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = 0.61078 * math.exp((17.27 * dewpoint_c) / (dewpoint_c + 237.3))
    return max(0.0, es - ea)


def liang_albedo(
    blue: np.ndarray | float,
    red: np.ndarray | float,
    nir: np.ndarray | float,
    swir1: np.ndarray | float,
    swir2: np.ndarray | float,
) -> np.ndarray | float:
    """Liang (2001) narrowband-to-broadband shortwave surface albedo."""
    return 0.356 * blue + 0.130 * red + 0.373 * nir + 0.085 * swir1 + 0.072 * swir2 - 0.0018


def sobrino_emissivity(ndvi: np.ndarray, red_sr: np.ndarray) -> np.ndarray:
    """Sobrino et al. (2004) NDVI-threshold land surface emissivity."""
    pv = np.clip((ndvi - 0.2) / 0.3, 0.0, 1.0) ** 2
    emis_mixed = 0.986 + 0.004 * pv
    emis_soil = np.clip(0.979 - 0.035 * red_sr, 0.94, 0.99)
    out = np.where(ndvi < 0.2, emis_soil, emis_mixed)
    return np.where(ndvi > 0.5, 0.990, out)


def gee_retry(fn: Any, retries: int = 4, base_delay: float = 2.0, context: str = "GEE RPC") -> Any:
    """Execute a GEE call with exponential backoff; fail closed on exhaustion."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                sleep_s = base_delay * (2**attempt)
                logger.warning("%s failed (attempt %d/%d): %s; sleeping %.1fs", context, attempt + 1, retries, exc, sleep_s)
                time.sleep(sleep_s)
    raise SourceDataUnavailable(f"{context} failed after {retries} attempts: {last_exc}")


def gee_get_info(ee_obj: Any, retries: int = 4, base_delay: float = 2.0, context: str = "GEE getInfo") -> Any:
    return gee_retry(ee_obj.getInfo, retries=retries, base_delay=base_delay, context=context)


def utm_chip_grid(
    center_lat: float,
    center_lon: float,
    size_px: int,
    scale_m: float,
    crs: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact UTM origin, affineTransform, bounds, and GEE computePixels grid."""
    ee = require_gee()
    utm_crs = crs or local_utm_crs(center_lat, center_lon)
    pt_utm = ee.Geometry.Point([center_lon, center_lat]).transform(utm_crs, 1)
    cx, cy = gee_get_info(pt_utm.coordinates(), context="utm_center")
    half_extent = 0.5 * size_px * scale_m
    # Snap origin to multiples of scale_m for clean pixel alignment
    x0 = round((cx - half_extent) / scale_m) * scale_m
    y0 = round((cy + half_extent) / scale_m) * scale_m  # top-left north-up
    grid = {
        "dimensions": {"width": int(size_px), "height": int(size_px)},
        "affineTransform": {
            "scaleX": float(scale_m),
            "shearX": 0.0,
            "translateX": float(x0),
            "shearY": 0.0,
            "scaleY": -float(scale_m),
            "translateY": float(y0),
        },
        "crsCode": utm_crs,
    }
    meta = {
        "crs": utm_crs,
        "x0": float(x0),
        "y0": float(y0),
        "xmin": float(x0),
        "xmax": float(x0 + size_px * scale_m),
        "ymin": float(y0 - size_px * scale_m),
        "ymax": float(y0),
        "scale_m": float(scale_m),
        "size_px": int(size_px),
    }
    return grid, meta


def compute_pixels_array(
    ee_image: Any,
    bands: Sequence[str],
    grid: dict[str, Any],
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Fetch an EE image patch directly as a (C, H, W) numpy array via ee.data.computePixels."""
    ee = require_gee()
    img = ee_image.select(list(bands)).unmask(-9999.0)
    request = {
        "expression": img,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": grid,
    }
    arr = gee_retry(lambda: ee.data.computePixels(request), context=f"computePixels({len(bands)}b)")
    h = grid["dimensions"]["height"]
    w = grid["dimensions"]["width"]
    out = np.empty((len(bands), h, w), dtype=dtype)
    names = arr.dtype.names or ()
    for i, b in enumerate(bands):
        raw = arr[b] if b in names else arr[..., i]
        vals = raw.astype(np.float32)
        vals[vals <= -9998.0] = np.nan
        out[i] = vals.astype(dtype)
    return out
