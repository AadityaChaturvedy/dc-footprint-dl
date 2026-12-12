"""NASA ECOSTRESS Collection 2 (ECO_L2T_LSTE) nighttime LST search & COG chip fetcher."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import rasterio
from dotenv import load_dotenv
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds as win_from_bounds
from rasterio.windows import transform as win_transform

logger = logging.getLogger(__name__)

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
TRUSTED_EARTHDATA_SUFFIXES = (".nasa.gov", ".earthdata.nasa.gov")
IST_OFFSET = timedelta(hours=5, minutes=30)


def _load_earthdata_token() -> str:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    token = os.getenv("EARTHDATA_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "EARTHDATA_TOKEN is not set. Add it to .env (never commit .env) to query ECOSTRESS."
        )
    return token


class _EarthdataSession:
    """Requests session wrapper that preserves Bearer auth across NASA URS/LP DAAC redirects."""

    def __init__(self, token: str):
        import requests

        class _Session(requests.Session):
            def rebuild_auth(self, prepared_request: Any, response: Any) -> None:
                host = (urlparse(prepared_request.url).hostname or "").lower()
                if any(host == s.lstrip(".") or host.endswith(s) for s in TRUSTED_EARTHDATA_SUFFIXES):
                    prepared_request.headers["Authorization"] = f"Bearer {token}"
                else:
                    prepared_request.headers.pop("Authorization", None)

        self._session = _Session()
        self._session.headers.update({"Authorization": f"Bearer {token}"})

    def get(self, url: str, **kwargs: Any) -> Any:
        return self._session.get(url, **kwargs)


def _is_indian_nighttime(iso_utc: str, start_hr: int = 20, end_hr: int = 5) -> bool:
    dt_utc = datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    dt_ist = dt_utc.astimezone(timezone(IST_OFFSET))
    return dt_ist.hour >= start_hr or dt_ist.hour < end_hr


def search_ecostress_granules(
    bbox: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    night_only: bool = True,
    max_results: int = 50,
    token: str | None = None,
) -> list[dict[str, Any]]:
    """Query NASA CMR for ECO_L2T_LSTE v002 granules intersecting `bbox`=(W,S,E,N)."""
    tok = token or _load_earthdata_token()
    session = _EarthdataSession(tok)
    params = {
        "short_name": "ECO_L2T_LSTE",
        "version": "002",
        "bounding_box": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
        "page_size": max_results,
        "sort_key[]": "-start_date",
    }
    resp = session.get(CMR_GRANULES_URL, params=params, timeout=30)
    resp.raise_for_status()
    entries = resp.json().get("feed", {}).get("entry", [])

    granules: list[dict[str, Any]] = []
    for entry in entries:
        t_start = entry.get("time_start", "")
        if night_only and t_start and not _is_indian_nighttime(t_start):
            continue
        links = {}
        for link in entry.get("links", []):
            href = link.get("href", "")
            if not href.startswith("http"):
                continue
            if href.endswith("_LST.tif"):
                links["lst"] = href
            elif href.endswith("_QC.tif"):
                links["qc"] = href
            elif href.endswith("_cloud.tif"):
                links["cloud"] = href
        if "lst" in links:
            granules.append(
                {
                    "id": entry.get("id"),
                    "title": entry.get("title"),
                    "time_start": t_start,
                    "links": links,
                }
            )
    return granules


def _download_cog(session: _EarthdataSession, url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def fetch_ecostress_chip(
    granule: dict[str, Any],
    utm_bounds: tuple[float, float, float, float],
    utm_crs: str,
    out_shape: tuple[int, int] = (128, 128),
    cache_dir: Path | None = None,
    token: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Download/read ECOSTRESS LST + cloud/QC COGs and reproject onto UTM chip grid."""
    tok = token or _load_earthdata_token()
    session = _EarthdataSession(tok)
    tmp_dir = cache_dir or Path("/tmp/dcfp_ecostress_cache")
    gid = granule.get("title") or granule.get("id") or "granule"

    lst_path = _download_cog(session, granule["links"]["lst"], tmp_dir / f"{gid}_LST.tif")
    cloud_path = (
        _download_cog(session, granule["links"]["cloud"], tmp_dir / f"{gid}_cloud.tif")
        if "cloud" in granule["links"]
        else None
    )

    dst_h, dst_w = out_shape
    dst_transform = from_bounds(*utm_bounds, dst_w, dst_h)
    dst_lst = np.full((dst_h, dst_w), np.nan, dtype=np.float32)

    with rasterio.open(lst_path) as src:
        # Transform UTM bounds to source CRS to read only needed window
        from rasterio.warp import transform_bounds

        src_bounds = transform_bounds(utm_crs, src.crs, *utm_bounds, densify_pts=8)
        win = win_from_bounds(*src_bounds, transform=src.transform).round_offsets().round_lengths()
        arr_k = src.read(1, window=win, boundless=True, fill_value=0).astype(np.float32)
        src_tr = win_transform(win, src.transform)
        valid = np.isfinite(arr_k) & (arr_k > 240.0) & (arr_k < 360.0)

        if cloud_path is not None:
            with rasterio.open(cloud_path) as csrc:
                c_arr = csrc.read(1, window=win, boundless=True, fill_value=1)
                valid &= c_arr == 0

        arr_c = np.where(valid, arr_k - 273.15, np.nan).astype(np.float32)
        reproject(
            source=arr_c,
            destination=dst_lst,
            src_transform=src_tr,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=utm_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    dst_valid = np.isfinite(dst_lst) & (dst_lst > -10.0) & (dst_lst < 75.0)
    dst_lst = np.where(dst_valid, dst_lst, np.nan).astype(np.float32)
    return dst_lst, dst_valid
