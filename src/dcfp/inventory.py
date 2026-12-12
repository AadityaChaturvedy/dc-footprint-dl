"""Multi-source Indian data centre inventory, OSM hard-negative sampler, and label QA."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import MultiPolygon, Point, Polygon, shape

from dcfp.gee import (
    OPEN_BUILDINGS_POLYGONS_COLLECTION,
    SourceDataUnavailable,
    gee_get_info,
    init_gee,
    require_gee,
)
from dcfp.sampling import METRO_CENTERS, assign_metro

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_COHORT_PATH = Path("/Users/aadityachaturvedy/Developer/UROP_DataCentre/config/dc_cohort_india.json")
INVENTORY_DIR = REPO_ROOT / "inventory"

OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)


def _overpass_query(ql: str, timeout: int = 90) -> dict[str, Any]:
    last_exc: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(2):
            try:
                resp = requests.post(
                    endpoint,
                    data={"data": ql},
                    headers={"User-Agent": "dc-footprint-dl/0.1 (academic EO research)"},
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("Overpass %s returned HTTP %s", endpoint, resp.status_code)
            except Exception as exc:
                last_exc = exc
                logger.warning("Overpass %s error: %s", endpoint, exc)
            time.sleep(2.0 * (attempt + 1))
    raise SourceDataUnavailable(f"All Overpass mirrors failed: {last_exc}")


def _overpass_elements_to_gdf(elements: list[dict[str, Any]], source_label: str) -> gpd.GeoDataFrame:
    rows = []
    for el in elements:
        tags = el.get("tags") or {}
        geom = None
        if "geometry" in el and el["geometry"]:
            coords = [(pt["lon"], pt["lat"]) for pt in el["geometry"]]
            if len(coords) >= 3:
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                poly = Polygon(coords)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if not poly.is_empty and poly.area > 0:
                    geom = poly
        elif el.get("type") == "relation" and "members" in el:
            outers = []
            for m in el["members"]:
                if m.get("role") == "outer" and m.get("geometry"):
                    c = [(pt["lon"], pt["lat"]) for pt in m["geometry"]]
                    if len(c) >= 3:
                        if c[0] != c[-1]:
                            c.append(c[0])
                        p = Polygon(c).buffer(0)
                        if not p.is_empty:
                            outers.append(p)
            if len(outers) == 1:
                geom = outers[0]
            elif len(outers) > 1:
                geom = MultiPolygon(outers).buffer(0)
        if geom is None:
            center = el.get("center") or ({"lat": el["lat"], "lon": el["lon"]} if "lat" in el else None)
            if center is not None:
                geom = Point(float(center["lon"]), float(center["lat"]))
        if geom is None:
            continue
        c = geom.centroid
        rows.append(
            {
                "osm_id": f"{el.get('type', 'n')[0]}{el.get('id')}",
                "site_name": tags.get("name") or tags.get("operator") or f"OSM_{el.get('id')}",
                "operator": tags.get("operator"),
                "source": source_label,
                "osm_tags": json.dumps({k: tags[k] for k in ("name", "operator", "building", "telecom", "amenity", "power", "shop") if k in tags}),
                "latitude": round(float(c.y), 6),
                "longitude": round(float(c.x), 6),
                "geometry": geom,
            }
        )
    if not rows:
        return gpd.GeoDataFrame(
            columns=["osm_id", "site_name", "operator", "source", "osm_tags", "latitude", "longitude", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def fetch_osm_dcs(
    bbox: tuple[float, float, float, float] = (6.5, 68.0, 37.5, 97.5),
    timeout: int = 90,
) -> gpd.GeoDataFrame:
    """Query Overpass for data centres in `(south, west, north, east)`."""
    s, w, n, e = bbox
    ql = f"""
    [out:json][timeout:{timeout}];
    (
      nwr["telecom"="data_center"]({s},{w},{n},{e});
      nwr["building"="data_center"]({s},{w},{n},{e});
      nwr["building"="data_centre"]({s},{w},{n},{e});
      nwr["amenity"="data_center"]({s},{w},{n},{e});
    );
    out geom center;
    """
    data = _overpass_query(ql, timeout=timeout)
    return _overpass_elements_to_gdf(data.get("elements", []), source_label="osm")


def fetch_osm_hard_negatives(
    dc_gdf: gpd.GeoDataFrame,
    metros: dict[str, tuple[float, float]] | None = None,
    radius_m: int = 20000,
    n_target: int = 350,
    min_dc_dist_m: float = 2000.0,
    area_range_m2: tuple[float, float] = (2000.0, 120000.0),
    seed: int = 42,
) -> gpd.GeoDataFrame:
    """Fetch OSM warehouses, industrial sheds, and malls >=2km from known DCs."""
    metro_map = metros or METRO_CENTERS
    dc_m = dc_gdf.to_crs("EPSG:3857")
    dc_excl = dc_m.geometry.buffer(min_dc_dist_m).union_all() if not dc_m.empty else None

    frames = []
    for metro, (lat, lon) in metro_map.items():
        ql = f"""
        [out:json][timeout:60];
        (
          way["building"~"^(warehouse|industrial)$"](around:{radius_m},{lat},{lon});
          way["shop"="mall"](around:{radius_m},{lat},{lon});
        );
        out geom 120;
        """
        try:
            data = _overpass_query(ql, timeout=75)
            gdf = _overpass_elements_to_gdf(data.get("elements", []), source_label="osm_hard_neg")
            if not gdf.empty:
                gdf["metro"] = metro
                frames.append(gdf)
        except Exception as exc:
            logger.warning("Hard negative Overpass pull skipped for %s: %s", metro, exc)
        time.sleep(2.0)

    if not frames:
        return gpd.GeoDataFrame(
            columns=["neg_id", "site_name", "metro", "area_m2", "latitude", "longitude", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    combined = combined[combined.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].drop_duplicates(subset=["osm_id"])
    proj = combined.to_crs("EPSG:3857")
    # Compute true metric area in local UTM approximation via cos(lat) factor on EPSG:3857
    cos_lat = np.cos(np.radians(combined["latitude"].to_numpy()))
    combined["area_m2"] = (proj.geometry.area.to_numpy() * (cos_lat**2)).round(1)
    combined = combined[
        (combined["area_m2"] >= area_range_m2[0]) & (combined["area_m2"] <= area_range_m2[1])
    ].copy()

    if dc_excl is not None:
        keep_mask = ~combined.to_crs("EPSG:3857").geometry.intersects(dc_excl)
        combined = combined[keep_mask].copy()

    if len(combined) > n_target:
        # Stratified sample across metros
        rng = np.random.default_rng(seed)
        per_m = max(1, n_target // max(1, combined["metro"].nunique()))
        sampled = []
        for _, grp in combined.groupby("metro"):
            take = min(len(grp), per_m)
            idx = rng.choice(len(grp), size=take, replace=False)
            sampled.append(grp.iloc[idx])
        combined = gpd.GeoDataFrame(pd.concat(sampled, ignore_index=True), geometry="geometry", crs="EPSG:4326")
        if len(combined) > n_target:
            combined = combined.iloc[:n_target].copy()

    combined = combined.reset_index(drop=True)
    combined["neg_id"] = [f"neg_{i+1:04d}_{r['metro'].lower()}" for i, (_, r) in enumerate(combined.iterrows())]
    return combined[["neg_id", "osm_id", "site_name", "metro", "area_m2", "osm_tags", "latitude", "longitude", "geometry"]]


def fetch_gee_hard_negatives(
    dc_gdf: gpd.GeoDataFrame,
    metros: dict[str, tuple[float, float]] | None = None,
    radius_m: int = 15000,
    per_metro_limit: int = 60,
    n_target: int = 350,
    min_dc_dist_m: float = 2000.0,
    area_range_m2: tuple[float, float] = (2000.0, 100000.0),
    seed: int = 42,
) -> gpd.GeoDataFrame:
    """Fetch large-roof non-DC buildings (>=2000 m^2) across Indian metros from GEE Open Buildings v3."""
    ee = require_gee()
    metro_map = metros or METRO_CENTERS
    dc_m = dc_gdf.to_crs("EPSG:3857")
    dc_excl = dc_m.geometry.buffer(min_dc_dist_m).union_all() if not dc_m.empty else None

    rows: list[dict[str, Any]] = []
    for metro, (lat, lon) in metro_map.items():
        fc = (
            ee.FeatureCollection(OPEN_BUILDINGS_POLYGONS_COLLECTION)
            .filterBounds(ee.Geometry.Point([lon, lat]).buffer(radius_m))
            .filter(ee.Filter.gte("confidence", 0.70))
            .filter(ee.Filter.gte("area_in_meters", area_range_m2[0]))
            .filter(ee.Filter.lte("area_in_meters", area_range_m2[1]))
            .limit(per_metro_limit)
        )
        try:
            info = gee_get_info(fc, retries=2, context=f"ob_hard_neg_{metro}")
        except Exception as exc:
            logger.warning("Open Buildings hard negatives skipped for %s: %s", metro, exc)
            continue
        for feat in info.get("features", []):
            geom_raw = feat.get("geometry")
            if not geom_raw:
                continue
            poly = shape(geom_raw)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area <= 0:
                continue
            c = poly.centroid
            props = feat.get("properties") or {}
            rows.append(
                {
                    "site_name": f"OBv3_large_roof_{metro}",
                    "metro": metro,
                    "area_m2": round(float(props.get("area_in_meters") or 0.0), 1),
                    "source": "open_buildings_v3_large_roof",
                    "latitude": round(float(c.y), 6),
                    "longitude": round(float(c.x), 6),
                    "geometry": poly,
                }
            )

    if not rows:
        return gpd.GeoDataFrame(
            columns=["neg_id", "site_name", "metro", "area_m2", "source", "latitude", "longitude", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    combined = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    if dc_excl is not None:
        keep = ~combined.to_crs("EPSG:3857").geometry.intersects(dc_excl)
        combined = combined[keep].copy()

    if len(combined) > n_target:
        rng = np.random.default_rng(seed)
        per_m = max(1, n_target // max(1, combined["metro"].nunique()))
        sampled = []
        for _, grp in combined.groupby("metro"):
            take = min(len(grp), per_m)
            sel = rng.choice(len(grp), size=take, replace=False)
            sampled.append(grp.iloc[sel])
        combined = gpd.GeoDataFrame(pd.concat(sampled, ignore_index=True), geometry="geometry", crs="EPSG:4326")
        if len(combined) > n_target:
            combined = combined.iloc[:n_target].copy()

    combined = combined.reset_index(drop=True)
    combined["neg_id"] = [f"neg_{i+1:04d}_{r['metro'].lower()}" for i, (_, r) in enumerate(combined.iterrows())]
    return combined[["neg_id", "site_name", "metro", "area_m2", "source", "latitude", "longitude", "geometry"]]


def fetch_osm_substations(
    metros: dict[str, tuple[float, float]] | None = None,
    radius_m: int = 30000,
) -> gpd.GeoDataFrame:
    """Fetch OSM power substations across Indian DC metros for Module B proximity features."""
    metro_map = metros or METRO_CENTERS
    frames = []
    for metro, (lat, lon) in metro_map.items():
        ql = f"""
        [out:json][timeout:45];
        (
          node["power"="substation"](around:{radius_m},{lat},{lon});
          way["power"="substation"](around:{radius_m},{lat},{lon});
        );
        out center 200;
        """
        try:
            data = _overpass_query(ql, timeout=60)
            gdf = _overpass_elements_to_gdf(data.get("elements", []), source_label="osm_substation")
            if not gdf.empty:
                gdf["geometry"] = gdf.geometry.centroid
                gdf["metro"] = metro
                frames.append(gdf)
        except Exception as exc:
            logger.warning("Substation pull skipped for %s: %s", metro, exc)
        time.sleep(1.5)
    if not frames:
        return gpd.GeoDataFrame(columns=["osm_id", "site_name", "metro", "latitude", "longitude", "geometry"], geometry="geometry", crs="EPSG:4326")
    out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    return out.drop_duplicates(subset=["osm_id"]).reset_index(drop=True)


def load_seed_peeringdb(seed_path: Path | None = None) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Copy (if needed) and load the 64-site PeeringDB seed cohort & matched controls."""
    dest = INVENTORY_DIR / "seed_peeringdb_india.json"
    src = seed_path or (dest if dest.exists() else LEGACY_COHORT_PATH)
    payload = json.loads(Path(src).read_text(encoding="utf-8"))
    if not dest.exists() and Path(src) != dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    dc_rows, ctrl_rows = [], []
    for s in payload.get("sites", []):
        dc_rows.append(
            {
                "site_id": s["site_id"],
                "site_name": s["site_name"],
                "city": s.get("city"),
                "region": s.get("region"),
                "latitude": float(s["latitude"]),
                "longitude": float(s["longitude"]),
                "peeringdb_id": s.get("peeringdb_id"),
                "peeringdb_created_year": s.get("peeringdb_created_year"),
                "peeringdb_net_count": s.get("peeringdb_net_count"),
                "source": "peeringdb",
                "source_url": f"https://www.peeringdb.com/fac/{s['peeringdb_id']}",
                "geometry": Point(float(s["longitude"]), float(s["latitude"])),
            }
        )
        ctrl = s.get("matched_control")
        if ctrl:
            ctrl_rows.append(
                {
                    "control_id": ctrl["control_id"],
                    "paired_site_id": s["site_id"],
                    "metro": assign_metro(float(ctrl["latitude"]), float(ctrl["longitude"])),
                    "latitude": float(ctrl["latitude"]),
                    "longitude": float(ctrl["longitude"]),
                    "ctrl_lcz": ctrl.get("ctrl_lcz"),
                    "ctrl_elev_m": ctrl.get("ctrl_elev_m"),
                    "geometry": Point(float(ctrl["longitude"]), float(ctrl["latitude"])).buffer(0.00225),
                }
            )
    return (
        gpd.GeoDataFrame(dc_rows, geometry="geometry", crs="EPSG:4326"),
        gpd.GeoDataFrame(ctrl_rows, geometry="geometry", crs="EPSG:4326"),
    )


def load_curated_csv(csv_path: Path | None = None) -> gpd.GeoDataFrame:
    path = csv_path or (INVENTORY_DIR / "curated_india_dcs.csv")
    df = pd.read_csv(path)
    df["source"] = "curated"
    geom = [Point(float(lon), float(lat)) for lat, lon in zip(df["latitude"], df["longitude"])]
    return gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")


def _to_metric_buffer(geom: Any, lat: float, radius_m: float = 150.0) -> Any:
    """Create an approximate metric buffer in WGS84 degrees around a point."""
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    from shapely.affinity import scale

    circle = Point(geom.x, geom.y).buffer(1.0, resolution=16)
    return scale(circle, xfact=dlon, yfact=dlat, origin=(geom.x, geom.y))


def merge_sources(
    pdb_gdf: gpd.GeoDataFrame,
    osm_gdf: gpd.GeoDataFrame,
    curated_gdf: gpd.GeoDataFrame,
    cluster_dist_m: float = 300.0,
) -> gpd.GeoDataFrame:
    """Cluster nearby records (<300 m) with attribute precedence curated > osm > peeringdb."""
    records: list[dict[str, Any]] = []
    for gdf, prio in ((curated_gdf, 3), (osm_gdf, 2), (pdb_gdf, 1)):
        if gdf is None or gdf.empty:
            continue
        gdf_m = gdf.to_crs("EPSG:3857")
        for idx, row in gdf.iterrows():
            d = row.to_dict()
            d["_prio"] = prio
            d["_geom_wgs"] = row.geometry
            d["_pt_m"] = gdf_m.loc[idx].geometry.centroid
            d["_is_poly"] = row.geometry.geom_type in ("Polygon", "MultiPolygon")
            records.append(d)

    # Greedy clustering from highest priority down
    records.sort(key=lambda r: (r["_prio"], int(r["_is_poly"])), reverse=True)
    clusters: list[list[dict[str, Any]]] = []
    for rec in records:
        placed = False
        for cl in clusters:
            anchor = cl[0]["_pt_m"]
            if rec["_pt_m"].distance(anchor) <= cluster_dist_m:
                cl.append(rec)
                placed = True
                break
        if not placed:
            clusters.append([rec])

    merged_rows = []
    for i, cl in enumerate(clusters):
        # Pick highest priority for attributes; prefer OSM/polygon for geometry
        attr_src = cl[0]
        poly_cands = [r for r in cl if r["_is_poly"]]
        if poly_cands:
            geom = poly_cands[0]["_geom_wgs"]
            geom_quality = "osm_polygon"
        else:
            geom = _to_metric_buffer(attr_src["_geom_wgs"].centroid, float(attr_src["latitude"]), radius_m=150.0)
            geom_quality = "point_buffer_needs_qa"

        def _pick(field: str) -> Any:
            for r in cl:
                v = r.get(field)
                if v is not None and not (isinstance(v, float) and math.isnan(v)) and str(v).strip() != "":
                    return v
            return None

        c = geom.centroid
        lat, lon = round(float(c.y), 6), round(float(c.x), 6)
        sources = sorted({str(r.get("source")) for r in cl if r.get("source")})
        pdb_id = _pick("peeringdb_id")
        comm_yr = _pick("commissioning_year")
        if comm_yr is None:
            comm_yr = _pick("peeringdb_created_year")

        merged_rows.append(
            {
                "site_id": _pick("facility_key") or _pick("site_id") or f"dc_{i+1:03d}",
                "site_name": _pick("site_name"),
                "operator": _pick("operator"),
                "city": _pick("city"),
                "region": _pick("region"),
                "metro": assign_metro(lat, lon),
                "latitude": lat,
                "longitude": lon,
                "commissioning_year": int(float(comm_yr)) if comm_yr is not None else None,
                "construction_start_year": int(float(_pick("construction_start_year"))) if _pick("construction_start_year") is not None else None,
                "it_load_mw": float(_pick("it_load_mw")) if _pick("it_load_mw") is not None else None,
                "campus_planned_mw": float(_pick("campus_planned_mw")) if _pick("campus_planned_mw") is not None else None,
                "peeringdb_id": int(float(pdb_id)) if pdb_id is not None else None,
                "ref_id": _pick("ref_id"),
                "source_url": _pick("source_url"),
                "sources": ",".join(sources),
                "geometry_quality": geom_quality,
                "geometry": geom,
            }
        )

    out = gpd.GeoDataFrame(merged_rows, geometry="geometry", crs="EPSG:4326")
    proj = out.to_crs("EPSG:3857")
    cos_lat = np.cos(np.radians(out["latitude"].to_numpy()))
    out["area_m2"] = (proj.geometry.area.to_numpy() * (cos_lat**2)).round(1)
    return out


def enrich_point_footprints_open_buildings(dc_gdf: gpd.GeoDataFrame, batch_size: int = 12) -> gpd.GeoDataFrame:
    """Replace point-buffer fallback geometries with Google Open Buildings v3 polygons via batched GEE RPCs."""
    ee = require_gee()
    out = dc_gdf.copy()
    mask = out["geometry_quality"] == "point_buffer_needs_qa"
    target_indices = list(out[mask].index)
    if not target_indices:
        return out

    updated = 0
    n_batches = (len(target_indices) + batch_size - 1) // batch_size
    for b_idx in range(n_batches):
        batch_ids = target_indices[b_idx * batch_size : (b_idx + 1) * batch_size]
        coords = [[float(out.loc[i, "longitude"]), float(out.loc[i, "latitude"])] for i in batch_ids]
        batch_geom = ee.Geometry.MultiPoint(coords).buffer(100)
        fc = (
            ee.FeatureCollection(OPEN_BUILDINGS_POLYGONS_COLLECTION)
            .filterBounds(batch_geom)
            .filter(ee.Filter.gte("confidence", 0.65))
        )
        logger.info("Open Buildings batch %d/%d (%d sites)...", b_idx + 1, n_batches, len(batch_ids))
        try:
            info = gee_get_info(fc, retries=2, context=f"ob_enrich_batch_{b_idx + 1}")
        except Exception as exc:
            logger.warning("Open Buildings batch %d skipped: %s", b_idx + 1, exc)
            continue

        feats = info.get("features", [])
        cand_rows = []
        for f in feats:
            g = f.get("geometry")
            if g:
                poly = shape(g)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if not poly.is_empty and poly.area > 0:
                    area_m2 = float((f.get("properties") or {}).get("area_in_meters") or 0.0)
                    cand_rows.append((poly, area_m2))

        if not cand_rows:
            continue

        for idx in batch_ids:
            lat = float(out.loc[idx, "latitude"])
            lon = float(out.loc[idx, "longitude"])
            # ~100 m degree radius around point
            search_circle = Point(lon, lat).buffer(100.0 / 111320.0)
            hits = [item for item in cand_rows if item[0].intersects(search_circle)]
            if not hits:
                continue
            hits.sort(key=lambda item: item[1], reverse=True)
            top_polys = [p for p, _ in hits[:3]]
            merged = top_polys[0] if len(top_polys) == 1 else MultiPolygon(top_polys).buffer(0)
            # Check metric area >= 250 m^2 before overwriting fallback buffer
            cos_lat = math.cos(math.radians(lat))
            approx_m2 = float(
                gpd.GeoSeries([merged], crs="EPSG:4326").to_crs("EPSG:3857").area.iloc[0] * (cos_lat**2)
            )
            if approx_m2 >= 250.0:
                out.at[idx, "geometry"] = merged
                out.at[idx, "geometry_quality"] = "open_buildings_v3"
                updated += 1

    if updated:
        proj = out.to_crs("EPSG:3857")
        cos_lat = np.cos(np.radians(out["latitude"].to_numpy()))
        out["area_m2"] = (proj.geometry.area.to_numpy() * (cos_lat**2)).round(1)
    logger.info("Enriched %d point-buffer DCs with Open Buildings v3 footprints.", updated)
    return out


def validate_inventory(dc_gdf: gpd.GeoDataFrame, neg_gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    """Run strict QA checks on DC & hard-negative GeoDataFrames."""
    issues: list[str] = []
    if not dc_gdf.geometry.is_valid.all():
        issues.append("invalid_dc_geometry")
    if not neg_gdf.empty and not neg_gdf.geometry.is_valid.all():
        issues.append("invalid_neg_geometry")

    in_india = (
        dc_gdf["latitude"].between(6.5, 37.5) & dc_gdf["longitude"].between(68.0, 97.5)
    ).all()
    if not in_india:
        issues.append("dc_outside_india_bbox")

    if "area_m2" in dc_gdf.columns:
        bad_area = dc_gdf[(dc_gdf["area_m2"] < 200.0) | (dc_gdf["area_m2"] > 2_000_000.0)]
        if not bad_area.empty:
            issues.append(f"dc_area_out_of_bounds:{len(bad_area)}")

    if "source_url" in dc_gdf.columns:
        curated = dc_gdf[dc_gdf["sources"].str.contains("curated", na=False)]
        missing_url = curated[curated["source_url"].isna() | (curated["source_url"].astype(str).str.strip() == "")]
        if not missing_url.empty:
            issues.append(f"curated_missing_url:{len(missing_url)}")

    if not neg_gdf.empty and not dc_gdf.empty:
        dc_union = dc_gdf.to_crs("EPSG:3857").geometry.buffer(500.0).union_all()
        overlap = neg_gdf.to_crs("EPSG:3857").geometry.intersects(dc_union)
        if overlap.any():
            issues.append(f"dc_neg_overlap:{int(overlap.sum())}")

    return {
        "n_dcs": int(len(dc_gdf)),
        "n_dcs_with_mw": int(dc_gdf["it_load_mw"].notna().sum()) if "it_load_mw" in dc_gdf.columns else 0,
        "n_dcs_with_comm_year": int(dc_gdf["commissioning_year"].notna().sum()) if "commissioning_year" in dc_gdf.columns else 0,
        "n_hard_negatives": int(len(neg_gdf)),
        "geometry_quality_counts": dc_gdf["geometry_quality"].value_counts().to_dict() if "geometry_quality" in dc_gdf.columns else {},
        "metro_counts": dc_gdf["metro"].value_counts().to_dict() if "metro" in dc_gdf.columns else {},
        "issues": issues,
        "qa_passed": len(issues) == 0,
    }


def build_inventory(
    skip_gee_enrich: bool = False,
    with_osm: bool = False,
    include_global_osm: bool = False,
) -> dict[str, Any]:
    INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
    pdb_gdf, ctrl_gdf = load_seed_peeringdb()
    curated_gdf = load_curated_csv()

    osm_gdf = gpd.GeoDataFrame(
        columns=["osm_id", "site_name", "operator", "source", "osm_tags", "latitude", "longitude", "geometry"],
        geometry="geometry",
        crs="EPSG:4326",
    )
    if with_osm:
        logger.info("Fetching Indian OSM data centres via Overpass...")
        try:
            osm_gdf = fetch_osm_dcs()
        except Exception as exc:
            logger.warning("Overpass DC pull failed (%s); continuing without OSM DCs.", exc)
        logger.info("OSM India DCs fetched: %d", len(osm_gdf))

    dc_gdf = merge_sources(pdb_gdf, osm_gdf, curated_gdf, cluster_dist_m=300.0)
    gee_ok = init_gee()
    if not skip_gee_enrich and gee_ok:
        dc_gdf = enrich_point_footprints_open_buildings(dc_gdf)

    neg_gdf = gpd.GeoDataFrame()
    if with_osm:
        try:
            neg_gdf = fetch_osm_hard_negatives(dc_gdf)
        except Exception as exc:
            logger.warning("Overpass hard negatives failed (%s); falling back to GEE Open Buildings v3.", exc)
    if neg_gdf.empty and gee_ok:
        logger.info("Sampling large-roof hard negatives from GEE Open Buildings v3...")
        neg_gdf = fetch_gee_hard_negatives(dc_gdf)

    sub_gdf = gpd.GeoDataFrame(
        columns=["osm_id", "site_name", "metro", "latitude", "longitude", "geometry"],
        geometry="geometry",
        crs="EPSG:4326",
    )
    if with_osm:
        try:
            sub_gdf = fetch_osm_substations()
        except Exception as exc:
            logger.warning("Overpass substations pull failed (%s); writing empty substation layer.", exc)

    qa = validate_inventory(dc_gdf, neg_gdf)

    dc_gdf.to_file(INVENTORY_DIR / "dc_india.geojson", driver="GeoJSON")
    neg_gdf.to_file(INVENTORY_DIR / "hard_negatives_india.geojson", driver="GeoJSON")
    ctrl_gdf.to_file(INVENTORY_DIR / "controls_india.geojson", driver="GeoJSON")
    sub_gdf.to_file(INVENTORY_DIR / "substations_india.geojson", driver="GeoJSON")
    (INVENTORY_DIR / "qa_report.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    if include_global_osm and with_osm:
        global_boxes = [
            (24.0, -125.0, 50.0, -66.0),  # North America
            (35.0, -10.0, 60.0, 30.0),    # Europe
            (-10.0, 95.0, 45.0, 145.0),   # East/SE Asia
        ]
        g_parts = []
        for b in global_boxes:
            try:
                g_parts.append(fetch_osm_dcs(b, timeout=120))
                time.sleep(3.0)
            except Exception as exc:
                logger.warning("Global OSM box %s skipped: %s", b, exc)
        if g_parts:
            g_all = gpd.GeoDataFrame(pd.concat(g_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326").drop_duplicates("osm_id")
            g_all.to_file(INVENTORY_DIR / "dc_global_osm.geojson", driver="GeoJSON")
            qa["n_global_osm_dcs"] = int(len(g_all))

    logger.info("Inventory build complete: %s", qa)
    return qa


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build & validate Indian data centre inventory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--skip-gee-enrich", action="store_true")
    b.add_argument("--with-osm", action="store_true", help="Also query OSM Overpass for DCs, warehouses, and substations")
    b.add_argument("--global-osm", action="store_true")
    args = parser.parse_args()
    if args.cmd == "build":
        build_inventory(skip_gee_enrich=args.skip_gee_enrich, with_osm=args.with_osm, include_global_osm=args.global_osm)


if __name__ == "__main__":
    main()
