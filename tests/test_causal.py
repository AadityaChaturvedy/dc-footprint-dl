import numpy as np
import pandas as pd

from dcfp.causal import benjamini_hochberg_fdr, mann_kendall_theil_sen, run_staggered_event_study


def test_staggered_did2s_recovers_treatment_effect():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(30):
        comm_yr = 2021 if i < 8 else (2023 if i < 16 else np.nan)
        for yr in range(2018, 2026):
            post = int(not np.isnan(comm_yr) and yr >= comm_yr)
            y = 2.0 + 0.1 * i + 0.4 * (yr - 2018) + (1.5 * post) + rng.normal(0.0, 0.15)
            rows.append({"site_id": f"dc_{i:02d}", "year": yr, "commissioning_year": comm_yr, "op_resid": y})
    df = pd.DataFrame(rows)
    res = run_staggered_event_study(df, outcome_col="op_resid")
    assert res["status"] == "success"
    est = res["static_att"]["estimate"]
    assert 1.2 <= est <= 1.8
    assert res["pre_trend_chi2_p"] is not None and res["pre_trend_chi2_p"] > 0.05

    qs = benjamini_hochberg_fdr([0.001, 0.04, None, 0.20])
    assert qs[2] is None and qs[0] < 0.01

    mk = mann_kendall_theil_sen([2019, 2020, 2021, 2022, 2023], [0.1, 0.3, 0.5, 0.7, 0.9])
    assert abs(mk["theil_sen_slope_per_yr"] - 0.2) < 1e-6


def test_staggered_did2s_drops_always_treated_and_singletons():
    rng = np.random.default_rng(11)
    rows = []
    # Mix of always-treated (2017), 1-pre-year singleton (2020), staggered (2021-2023), and not-yet-treated (2025)
    cohorts = [2017] * 6 + [2020] * 4 + [2021] * 6 + [2022] * 6 + [2023] * 6 + [2025] * 6
    for i, comm_yr in enumerate(cohorts):
        for yr in range(2019, 2025):
            post = int(yr >= comm_yr)
            y = 1.0 + 0.05 * i + 0.2 * (yr - 2019) + (1.2 * post) + rng.normal(0.0, 0.1)
            rows.append({"site_id": f"s_{i:02d}", "year": yr, "commissioning_year": comm_yr, "metric": y})
    res = run_staggered_event_study(pd.DataFrame(rows), outcome_col="metric")
    assert res["status"] == "success"
    assert res["n_units_dropped_pre_filter"] == 10
    assert res["n_units"] == 24
    assert 0.9 <= res["static_att"]["estimate"] <= 1.5
