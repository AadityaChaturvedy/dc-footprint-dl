import geopandas as gpd
from shapely.geometry import Point, Polygon

from dcfp.inventory import merge_sources, validate_inventory


def test_merge_sources_precedence_and_qa():
    # Two records 50 m apart: curated (point) + OSM (polygon) -> merge keeping OSM polygon & curated attrs
    cur = gpd.GeoDataFrame(
        [{
            "facility_key": "test_dc",
            "site_name": "Curated Name",
            "operator": "OpA",
            "city": "Mumbai",
            "region": "MH",
            "latitude": 19.1000,
            "longitude": 72.9000,
            "commissioning_year": 2022,
            "it_load_mw": 25.0,
            "source": "curated",
            "source_url": "https://example.com/dc",
            "geometry": Point(72.9000, 19.1000),
        }],
        geometry="geometry",
        crs="EPSG:4326",
    )
    osm_poly = Polygon([(72.8998, 19.0998), (72.9004, 19.0998), (72.9004, 19.1004), (72.8998, 19.1004)])
    osm = gpd.GeoDataFrame(
        [{
            "site_name": "OSM Name",
            "latitude": 19.1001,
            "longitude": 72.9001,
            "source": "osm",
            "geometry": osm_poly,
        }],
        geometry="geometry",
        crs="EPSG:4326",
    )
    pdb = gpd.GeoDataFrame(columns=["site_id", "site_name", "latitude", "longitude", "source", "geometry"], geometry="geometry", crs="EPSG:4326")

    merged = merge_sources(pdb, osm, cur, cluster_dist_m=300.0)
    assert len(merged) == 1
    assert merged.iloc[0]["site_name"] == "Curated Name"
    assert merged.iloc[0]["it_load_mw"] == 25.0
    assert merged.iloc[0]["geometry_quality"] == "osm_polygon"

    neg_ok = gpd.GeoDataFrame(
        [{"neg_id": "neg1", "geometry": Polygon([(72.95, 19.15), (72.951, 19.15), (72.951, 19.151), (72.95, 19.151)])}],
        geometry="geometry",
        crs="EPSG:4326",
    )
    qa_ok = validate_inventory(merged, neg_ok)
    assert qa_ok["qa_passed"]

    # Missing URL on curated site triggers QA issue
    bad = merged.copy()
    bad["source_url"] = ""
    qa_bad = validate_inventory(bad, neg_ok)
    assert not qa_bad["qa_passed"]
    assert any("curated_missing_url" in iss for iss in qa_bad["issues"])
