"""Staggered Difference-in-Differences (did2s), HAC series summaries, Mann-Kendall, and BH-FDR."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats


def summarize_scene_series(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize time-ordered anomaly series with Newey-West lag-1 HAC SE and block bootstrap."""
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    n = len(arr)
    if n == 0:
        return {"n_scenes": 0, "mean": None, "median": None, "sd": None, "se_hac_lag1": None, "p_value_ttest_hac": None}
    mean_v = float(np.mean(arr))
    median_v = float(np.median(arr))
    if n == 1:
        return {"n_scenes": 1, "mean": round(mean_v, 4), "median": round(median_v, 4), "sd": None, "se_hac_lag1": None, "p_value_ttest_hac": None}

    sd_v = float(np.std(arr, ddof=1))
    se_naive = sd_v / math.sqrt(n)
    centered = arr - mean_v
    denom = float(np.sum(centered**2))
    r1 = max(-0.95, min(0.95, float(np.sum(centered[1:] * centered[:-1]) / denom))) if denom > 0 and n > 2 else 0.0
    se_hac = se_naive * math.sqrt(max(0.25, 1.0 + r1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_stat = mean_v / se_hac if se_hac > 0 else 0.0
    p_ttest = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if se_hac > 0 else 1.0

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    if n >= 6:
        block = 2
        n_blocks = int(math.ceil(n / block))
        starts = np.arange(0, n - block + 1)
        for b in range(n_boot):
            chosen = rng.choice(starts, size=n_blocks, replace=True)
            boot_means[b] = float(np.mean(np.concatenate([arr[s : s + block] for s in chosen])[:n]))
    else:
        for b in range(n_boot):
            boot_means[b] = float(np.mean(rng.choice(arr, size=n, replace=True)))
    ci_b_low, ci_b_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_scenes": n,
        "mean": round(mean_v, 4),
        "median": round(median_v, 4),
        "sd": round(sd_v, 4),
        "lag1_autocorr": round(r1, 4),
        "se_hac_lag1": round(se_hac, 4),
        "ci95_hac_low": round(mean_v - t_crit * se_hac, 4),
        "ci95_hac_high": round(mean_v + t_crit * se_hac, 4),
        "ci95_boot_low": round(float(ci_b_low), 4),
        "ci95_boot_high": round(float(ci_b_high), 4),
        "p_value_ttest_hac": p_ttest,
    }


def benjamini_hochberg_fdr(p_values: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR q-values preserving None entries."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    m = len(valid_idx)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda i: float(p_values[i]))  # type: ignore[arg-type]
    q_vals = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = ordered[rank_rev]
        raw_q = float(p_values[idx]) * m / (rank_rev + 1)  # type: ignore[arg-type]
        prev = min(prev, raw_q)
        q_vals[rank_rev] = min(1.0, prev)
    for pos, idx in enumerate(ordered):
        out[idx] = float(q_vals[pos])
    return out


def mann_kendall_theil_sen(years: Sequence[int | float], values: Sequence[float]) -> dict[str, Any]:
    """Mann-Kendall trend test and Theil-Sen slope with 95% CI."""
    pts = [(float(yr), float(val)) for yr, val in zip(years, values) if val is not None and math.isfinite(float(val))]
    pts.sort(key=lambda x: x[0])
    n = len(pts)
    if n < 4:
        return {"n_years": n, "kendall_tau": None, "mk_p_value": None, "theil_sen_slope_per_yr": None}
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    s = sum(int(np.sign(y[j] - y[k])) for k in range(n - 1) for j in range(k + 1, n))
    _, counts = np.unique(y, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - float(np.sum(counts * (counts - 1) * (2 * counts + 5)))) / 18.0
    z = (s - np.sign(s)) / math.sqrt(var_s) if var_s > 0 and s != 0 else 0.0
    p_mk = float(2.0 * stats.norm.sf(abs(z))) if var_s > 0 else 1.0
    tau = float(stats.kendalltau(x, y).statistic)
    ts = stats.theilslopes(y, x, alpha=0.95)
    return {
        "n_years": n,
        "kendall_tau": round(tau, 4),
        "mk_p_value": p_mk,
        "theil_sen_slope_per_yr": round(float(ts.slope), 4),
        "theil_sen_ci95_low": round(float(ts.low_slope), 4),
        "theil_sen_ci95_high": round(float(ts.high_slope), 4),
    }


def run_staggered_event_study(
    panel_df: pd.DataFrame,
    outcome_col: str,
    unit_col: str = "site_id",
    time_col: str = "year",
    treat_year_col: str = "commissioning_year",
    min_rel: int = -4,
    max_rel: int = 5,
) -> dict[str, Any]:
    """Gardner (2022) two-stage staggered DiD (`did2s`) + dynamic event study via `pyfixest`."""
    df = panel_df.dropna(subset=[unit_col, time_col, outcome_col]).copy()
    df["_unit_id"] = pd.factorize(df[unit_col])[0].astype("int64")
    df[time_col] = df[time_col].astype(int)
    # Never-treated units have NaN or <=0 / >=9999 in treat_year_col -> encode rel_year = -999
    has_treat = df[treat_year_col].notna()
    df["post"] = 0
    df.loc[has_treat, "post"] = (df.loc[has_treat, time_col] >= df.loc[has_treat, treat_year_col].astype(int)).astype(int)
    df["rel_year"] = -999
    df.loc[has_treat, "rel_year"] = (df.loc[has_treat, time_col] - df.loc[has_treat, treat_year_col].astype(int)).clip(lower=min_rel, upper=max_rel)

    # Drop always-treated (0 pre obs) and singleton-FE units (1 pre obs) plus years with no untreated obs
    n_units_before = int(df[unit_col].nunique())
    while True:
        pre = df[df["post"] == 0]
        keep_u = pre.groupby(unit_col).size()
        keep_u = keep_u[keep_u >= 2].index
        keep_t = pre[pre[unit_col].isin(keep_u)].groupby(time_col).size()
        keep_t = keep_t[keep_t >= 1].index
        sub = df[df[unit_col].isin(keep_u) & df[time_col].isin(keep_t)]
        if len(sub) == len(df):
            break
        df = sub.copy()
    n_dropped = n_units_before - int(df[unit_col].nunique())
    df["_unit_id"] = pd.factorize(df[unit_col])[0].astype("int64")

    if df[unit_col].nunique() < 4 or len(df) < 20 or int(df["post"].sum()) < 3:
        return {"outcome": outcome_col, "status": "insufficient_observations", "n_obs": int(len(df))}

    first_stage = f"~ 0 | _unit_id + {time_col}"

    # 1. Static post-commissioning ATT via Gardner did2s
    fit_static = pf.did2s(
        data=df,
        yname=outcome_col,
        first_stage=first_stage,
        second_stage="~ post",
        treatment="post",
        cluster="_unit_id",
    )
    tidy_s = fit_static.tidy().loc["post"]
    att = float(tidy_s["Estimate"])
    se = float(tidy_s["Std. Error"])
    p_att = float(tidy_s["Pr(>|t|)"])

    # 2. Dynamic event study (omitting -1 and never-treated -999 as reference)
    fit_ev = pf.did2s(
        data=df,
        yname=outcome_col,
        first_stage=first_stage,
        second_stage="~ i(rel_year, ref=-1)",
        treatment="post",
        cluster="_unit_id",
    )
    tidy_ev = fit_ev.tidy()
    ev_rows = []
    pre_t_stats = []
    for idx_name, row in tidy_ev.iterrows():
        # Index names look like "C(rel_year, contr.treatment(base=-1))[T.-3]" or "rel_year::-3"
        name_s = str(idx_name)
        tau = None
        for cand in range(min_rel, max_rel + 1):
            if cand == -1:
                continue
            if name_s.endswith(f"[{cand}]") or name_s.endswith(f"T.{cand}]") or name_s.endswith(f"::{cand}"):
                tau = cand
                break
        if tau is None:
            continue
        est = float(row["Estimate"])
        se_r = float(row["Std. Error"])
        p_r = float(row["Pr(>|t|)"])
        ev_rows.append(
            {
                "rel_year": tau,
                "estimate": round(est, 4),
                "se_clustered": round(se_r, 4),
                "ci95_low": round(est - 1.96 * se_r, 4),
                "ci95_high": round(est + 1.96 * se_r, 4),
                "p_value": p_r,
            }
        )
        if tau <= -2:
            pre_t_stats.append((est / se_r) ** 2 if se_r > 0 else 0.0)

    ev_rows.append({"rel_year": -1, "estimate": 0.0, "se_clustered": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_value": None})
    ev_rows.sort(key=lambda r: r["rel_year"])

    pre_trend_p = float(stats.chi2.sf(sum(pre_t_stats), df=len(pre_t_stats))) if pre_t_stats else None

    return {
        "outcome": outcome_col,
        "status": "success",
        "n_units": int(df[unit_col].nunique()),
        "n_units_dropped_pre_filter": n_dropped,
        "n_obs": int(len(df)),
        "static_att": {
            "estimate": round(att, 4),
            "se_clustered": round(se, 4),
            "ci95_low": round(att - 1.96 * se, 4),
            "ci95_high": round(att + 1.96 * se, 4),
            "p_value": p_att,
        },
        "pre_trend_chi2_p": pre_trend_p,
        "event_study": ev_rows,
    }
