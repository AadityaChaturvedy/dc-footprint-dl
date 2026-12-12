import numpy as np

from dcfp.gee import (
    exclusive_end_date,
    imd_season,
    landsat_qa_clear_mask,
    landsat_sr_scale,
    landsat_st_b10_to_c,
    liang_albedo,
    local_utm_crs,
    sobrino_emissivity,
    tetens_vpd_kpa,
)


def test_landsat_scaling_and_qa():
    # DN 44000 -> ~26.24 C; DN 0 -> -124.15 C
    dn = np.array([44000.0, 46000.0])
    temp_c = landsat_st_b10_to_c(dn)
    assert np.allclose(temp_c, dn * 0.00341802 + 149.0 - 273.15)

    sr = landsat_sr_scale(np.array([0.0, 10000.0, 50000.0]))
    assert sr[0] == 0.0
    assert np.isclose(sr[1], 0.075)
    assert sr[2] == 1.0

    # QA bit 6 (clear bit in some versions) ignored by 0xBF; bits 0,1,2,3,4,5,7 fail
    qa = np.array([0, 64, 1, 2, 8, 16, 128], dtype=np.int64)
    mask = landsat_qa_clear_mask(qa)
    assert mask.tolist() == [True, True, False, False, False, False, False]


def test_physical_helpers():
    vpd = tetens_vpd_kpa(30.0, 20.0)
    assert vpd is not None and 1.8 < vpd < 2.0
    assert tetens_vpd_kpa(25.0, 25.0) == 0.0

    alb = liang_albedo(0.1, 0.1, 0.3, 0.2, 0.1)
    assert 0.15 < alb < 0.22

    emis = sobrino_emissivity(np.array([0.1, 0.35, 0.7]), np.array([0.2, 0.1, 0.05]))
    assert 0.94 <= emis[0] <= 0.99
    assert 0.986 <= emis[1] <= 0.990
    assert emis[2] == 0.990

    assert imd_season(1) == "Winter_DJF"
    assert imd_season(4) == "PreMonsoon_MAM"
    assert imd_season(7) == "Monsoon_JJAS"
    assert imd_season(11) == "PostMonsoon_ON"
    assert local_utm_crs(19.1, 72.9) == "EPSG:32643"
    assert exclusive_end_date("2024-12-31") == "2025-01-01"
