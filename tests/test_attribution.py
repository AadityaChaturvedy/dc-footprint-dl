import numpy as np

from dcfp.attribution import (
    conformal_interval_coverage,
    decompose_thermal_effect,
    energy_balance_plausibility,
    injection_mde_curve,
)


def test_decomposition_and_conformal_coverage():
    obs = np.full((16, 16), 34.0)
    pred_curr = np.full((16, 16), 33.5)
    pred_pre = np.full((16, 16), 31.0)
    pmask = np.ones((16, 16), dtype=np.uint8)
    dec = decompose_thermal_effect(obs, pred_curr, pred_pre, pmask)
    assert dec["total_effect_c"] == 3.0
    assert dec["land_conversion_c"] == 2.5
    assert dec["operational_residual_c"] == 0.5

    rng = np.random.default_rng(123)
    cal = np.abs(rng.normal(0.0, 1.0, size=2000))
    test = np.abs(rng.normal(0.0, 1.0, size=2000))
    cov = conformal_interval_coverage(cal, test, alpha=0.10)
    assert abs(cov["empirical_coverage"] - 0.90) <= 0.03


def test_injection_recovery_and_energy_balance():
    rng = np.random.default_rng(42)
    n, h, w = 8, 64, 64
    surf = np.zeros((n, 4, h, w), dtype=np.float32)
    met = np.zeros((n, 8), dtype=np.float32)
    lst = (30.0 + rng.normal(0.0, 0.1, size=(n, h, w))).astype(np.float32)
    valid = np.ones((n, h, w), dtype=bool)
    cal_resids = rng.normal(0.0, 0.08, size=500)

    def _perfect_bg_pred(s, m):
        return np.full((s.shape[0], s.shape[2], s.shape[3]), 30.0, dtype=np.float32)

    mde = injection_mde_curve(
        _perfect_bg_pred, surf, met, lst, valid, cal_resids,
        amplitudes=(2.0,), radii_m=(250.0,), pixel_size_m=30.0, alpha=0.05,
    )
    assert len(mde) == 1
    assert abs(mde[0]["recovery_bias_c"]) < 0.3
    assert mde[0]["detection_power"] == 1.0

    eb = energy_balance_plausibility(delta_t_c=0.5, parcel_area_m2=100_000.0, it_load_mw=20.0, pue=1.5)
    assert eb["q_dc_waste_mw"] == 30.0
    assert 0.0 < eb["plausibility_ratio_mid"] < 0.2
