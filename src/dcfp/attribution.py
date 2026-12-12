"""Attribution, deep ensemble decomposition, split-conformal inference, placebos, injection MDE, and energy balance."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy import stats

STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4 (CODATA 2018)


def ensemble_predict(
    models: Sequence[torch.nn.Module],
    x: torch.Tensor,
    met: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run deep ensemble and separate aleatoric + epistemic uncertainty."""
    mus, vars_ = [], []
    for m in models:
        m.eval()
        with torch.no_grad():
            mu, logvar = m(x, met)
            mus.append(mu)
            vars_.append(logvar.exp())
    mu_stack = torch.stack(mus, dim=0)
    var_stack = torch.stack(vars_, dim=0)

    mean_mu = mu_stack.mean(dim=0)
    aleatoric_var = var_stack.mean(dim=0)
    epistemic_var = mu_stack.var(dim=0, unbiased=False) if len(models) > 1 else torch.zeros_like(mean_mu)
    total_std = (aleatoric_var + epistemic_var).sqrt()
    return {
        "mu": mean_mu,
        "aleatoric_std": aleatoric_var.sqrt(),
        "epistemic_std": epistemic_var.sqrt(),
        "total_std": total_std,
    }


def decompose_thermal_effect(
    obs_lst: np.ndarray,
    pred_current: np.ndarray,
    pred_pre: np.ndarray,
    parcel_mask: np.ndarray,
) -> dict[str, float | None]:
    """Decompose parcel LST anomaly into land-conversion and operational components.

    total_effect         = obs - pred_pre
    land_conversion      = pred_current - pred_pre
    operational_residual = obs - pred_current
    """
    m = (parcel_mask > 0) & np.isfinite(obs_lst) & np.isfinite(pred_current) & np.isfinite(pred_pre)
    if not m.any():
        return {
            "n_pixels": 0,
            "total_effect_c": None,
            "land_conversion_c": None,
            "operational_residual_c": None,
        }
    total = float(np.mean(obs_lst[m] - pred_pre[m]))
    land_conv = float(np.mean(pred_current[m] - pred_pre[m]))
    op_res = float(np.mean(obs_lst[m] - pred_current[m]))
    return {
        "n_pixels": int(m.sum()),
        "total_effect_c": round(total, 4),
        "land_conversion_c": round(land_conv, 4),
        "operational_residual_c": round(op_res, 4),
    }


def split_conformal_pvalues(
    cal_resids: Sequence[float],
    test_resids: Sequence[float],
    two_sided: bool = False,
) -> np.ndarray:
    """Finite-sample valid split-conformal p-values (Angelopoulos & Bates, 2023)."""
    cal = np.asarray(cal_resids, dtype=float)
    cal = cal[np.isfinite(cal)]
    test = np.asarray(test_resids, dtype=float)
    n_cal = len(cal)
    if n_cal == 0:
        return np.full_like(test, np.nan, dtype=float)
    if two_sided:
        cal = np.abs(cal)
        test_cmp = np.abs(test)
    else:
        test_cmp = test
    # Count how many calibration residuals are >= each test residual
    exceed = np.sum(cal[:, None] >= test_cmp[None, :], axis=0)
    return (1.0 + exceed) / (n_cal + 1.0)


def conformal_interval_coverage(
    cal_abs_resids: Sequence[float],
    test_abs_resids: Sequence[float],
    alpha: float = 0.10,
) -> dict[str, float]:
    """Compute split-conformal radius q_hat and empirical test coverage for level 1-alpha."""
    cal = np.asarray(cal_abs_resids, dtype=float)
    cal = cal[np.isfinite(cal)]
    test = np.asarray(test_abs_resids, dtype=float)
    test = test[np.isfinite(test)]
    n = len(cal)
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    q_hat = float(np.quantile(cal, q_level, method="higher")) if hasattr(np, "quantile") else float(np.percentile(cal, 100.0 * q_level))
    cov = float(np.mean(test <= q_hat)) if len(test) > 0 else float("nan")
    return {"q_hat": round(q_hat, 4), "target_coverage": 1.0 - alpha, "empirical_coverage": round(cov, 4)}


def placebo_comparison(
    dc_resids: Sequence[float],
    warehouse_resids: Sequence[float],
    control_resids: Sequence[float],
) -> dict[str, Any]:
    """Compare DC operational residuals against held-out warehouse & matched-control placebos."""
    def _clean(vals: Sequence[float]) -> np.ndarray:
        a = np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=float)
        return a

    dc = _clean(dc_resids)
    wh = _clean(warehouse_resids)
    ct = _clean(control_resids)

    def _stats_block(a: np.ndarray) -> dict[str, Any]:
        if len(a) == 0:
            return {"n": 0, "mean": None, "median": None, "iqr": None}
        q75, q25 = np.percentile(a, [75, 25])
        return {
            "n": int(len(a)),
            "mean": round(float(np.mean(a)), 4),
            "median": round(float(np.median(a)), 4),
            "iqr": round(float(q75 - q25), 4),
        }

    def _diff_test(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        if len(a) < 2 or len(b) < 2:
            return {"welch_p": None, "mann_whitney_p": None}
        t_res = stats.ttest_ind(a, b, equal_var=False)
        u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
        return {"welch_p": float(t_res.pvalue), "mann_whitney_p": float(u_res.pvalue)}

    return {
        "dc": _stats_block(dc),
        "warehouse_placebo": _stats_block(wh),
        "control_placebo": _stats_block(ct),
        "dc_vs_warehouse": _diff_test(dc, wh),
        "dc_vs_control": _diff_test(dc, ct),
    }


def make_gaussian_plume(shape: tuple[int, int], amplitude_c: float, radius_m: float, pixel_size_m: float = 30.0) -> np.ndarray:
    """2D centered Gaussian thermal plume with peak `amplitude_c` and e^-0.5 scale `radius_m`."""
    h, w = shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    r2_m2 = (((yy - cy) * pixel_size_m) ** 2) + (((xx - cx) * pixel_size_m) ** 2)
    return (amplitude_c * np.exp(-0.5 * r2_m2 / (radius_m**2))).astype(np.float32)


def injection_mde_curve(
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    surf_chips: np.ndarray,
    met_chips: np.ndarray,
    lst_chips: np.ndarray,
    valid_masks: np.ndarray,
    cal_parcel_resids: Sequence[float],
    amplitudes: Sequence[float] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0),
    radii_m: Sequence[float] = (100.0, 250.0, 500.0),
    pixel_size_m: float = 30.0,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Inject synthetic thermal plumes onto held-out background chips to measure recovery & MDE."""
    n, _, h, w = surf_chips.shape
    pred_base = predict_fn(surf_chips, met_chips)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist_m = np.sqrt((((yy - cy) * pixel_size_m) ** 2) + (((xx - cx) * pixel_size_m) ** 2))

    results = []
    for radius_m in radii_m:
        core_mask = dist_m <= radius_m
        for amp in amplitudes:
            plume = make_gaussian_plume((h, w), amp, radius_m, pixel_size_m)
            true_core_means = []
            est_core_resids = []
            for i in range(n):
                m = valid_masks[i] & core_mask & np.isfinite(lst_chips[i])
                if not m.any():
                    continue
                injected_y = lst_chips[i] + plume
                true_core_means.append(float(np.mean(plume[m])))
                est_core_resids.append(float(np.mean(injected_y[m] - pred_base[i][m])))
            if not est_core_resids:
                continue
            pvals = split_conformal_pvalues(cal_parcel_resids, est_core_resids, two_sided=False)
            bias = float(np.mean(np.array(est_core_resids) - np.array(true_core_means)))
            rmse = float(np.sqrt(np.mean((np.array(est_core_resids) - np.array(true_core_means)) ** 2)))
            power = float(np.mean(pvals <= alpha))
            results.append(
                {
                    "amplitude_c": float(amp),
                    "radius_m": float(radius_m),
                    "n_chips": len(est_core_resids),
                    "true_core_mean_c": round(float(np.mean(true_core_means)), 4),
                    "estimated_resid_mean_c": round(float(np.mean(est_core_resids)), 4),
                    "recovery_bias_c": round(bias, 4),
                    "recovery_rmse_c": round(rmse, 4),
                    "detection_power": round(power, 4),
                }
            )
    return results


def energy_balance_plausibility(
    delta_t_c: float,
    parcel_area_m2: float,
    it_load_mw: float,
    pue: float = 1.5,
    h_c_range: tuple[float, float] = (10.0, 25.0),
    t_air_k: float = 303.15,
    emissivity: float = 0.95,
) -> dict[str, float]:
    """Compare implied sensible + radiative surface anomaly (MW) against facility waste heat."""
    rad_coeff = 4.0 * emissivity * STEFAN_BOLTZMANN * (t_air_k**3)  # ~6.0 W m^-2 K^-1 at 303 K
    q_dc_mw = pue * it_load_mw
    q_obs_low_mw = (h_c_range[0] + rad_coeff) * delta_t_c * parcel_area_m2 / 1e6
    q_obs_high_mw = (h_c_range[1] + rad_coeff) * delta_t_c * parcel_area_m2 / 1e6
    q_obs_mid_mw = 0.5 * (q_obs_low_mw + q_obs_high_mw)
    return {
        "q_dc_waste_mw": round(q_dc_mw, 3),
        "q_obs_low_mw": round(q_obs_low_mw, 3),
        "q_obs_high_mw": round(q_obs_high_mw, 3),
        "q_obs_mid_mw": round(q_obs_mid_mw, 3),
        "plausibility_ratio_mid": round(q_obs_mid_mw / q_dc_mw, 3) if q_dc_mw > 0 else float("nan"),
    }


def compute_integrated_gradients(
    model: torch.nn.Module,
    x: torch.Tensor,
    met: torch.Tensor,
    mask: torch.Tensor,
    n_steps: int = 25,
) -> dict[str, np.ndarray]:
    """Compute channel-wise Integrated Gradients via Captum for surface & met inputs."""
    from captum.attr import IntegratedGradients

    model.eval()

    def _forward_mean_mu(x_in: torch.Tensor, met_in: torch.Tensor) -> torch.Tensor:
        mu, _ = model(x_in, met_in)
        denom = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
        return (mu * mask).sum(dim=(1, 2, 3)) / denom

    ig = IntegratedGradients(_forward_mean_mu)
    attr_x, attr_met = ig.attribute(
        inputs=(x, met),
        baselines=(torch.zeros_like(x), torch.zeros_like(met)),
        n_steps=n_steps,
    )
    surf_imp = attr_x.abs().mean(dim=(0, 2, 3)).detach().cpu().numpy()
    met_imp = attr_met.abs().mean(dim=0).detach().cpu().numpy()
    return {"surface_channel_importance": surf_imp, "met_feature_importance": met_imp}
