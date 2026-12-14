"""Downstream evaluation CLI: thermal attribution, placebos, MDE, energy balance, and 5-D footprints."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import zarr

from dcfp.attribution import (
    conformal_interval_coverage,
    energy_balance_plausibility,
    injection_mde_curve,
    placebo_comparison,
    split_conformal_pvalues,
)
from dcfp.causal import benjamini_hochberg_fdr, mann_kendall_theil_sen, run_staggered_event_study
from dcfp.data import NormStats
from dcfp.figures import plot_event_study, plot_mde_curve, plot_placebo_and_decomposition
from dcfp.footprint import (
    build_site_profile_table,
    extract_annual_footprint_panel,
    extract_cluster_no2,
)
from dcfp.gee import init_gee
from dcfp.models import CounterfactualUNet
from dcfp.sampling import METRO_CENTERS
from dcfp.train import _amp_settings, select_device

logger = logging.getLogger(__name__)

INVENTORY_DIR = Path(__file__).resolve().parents[2] / "inventory"


def _load_ensemble(
    model_dir: Path,
    device: torch.device,
) -> tuple[dict[str, tuple[CounterfactualUNet, NormStats]], str]:
    ckpts = sorted(model_dir.glob("model_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No model_*.pt checkpoints found in {model_dir}")

    fold_models: dict[str, tuple[CounterfactualUNet, NormStats]] = {}
    cv_mode = "single"
    for pt_path in ckpts:
        ckpt = torch.load(pt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("cfg", {})
        cv_mode = str(cfg.get("cv_mode", cv_mode))
        model = CounterfactualUNet(
            in_chans=int(cfg.get("in_chans", 16)),
            met_dim=int(cfg.get("met_dim", 8)),
            encoder=str(cfg.get("encoder", "scratch")),
            base_ch=int(cfg.get("base_ch", 32)),
            pretrained=False,
            lora_r=int(cfg.get("lora_r", 8)),
            anchor_t2m=bool(cfg.get("anchor_t2m", False)),
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        norm = NormStats.from_dict(ckpt["norm"])
        fold_name = pt_path.stem.removeprefix("model_")
        fold_models[fold_name] = (model, norm)
    return fold_models, cv_mode


def _predict_chips(
    models_and_norms: list[tuple[CounterfactualUNet, NormStats]],
    surf: np.ndarray,
    met: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    n, _, h, w = surf.shape
    use_amp, amp_dtype, _ = _amp_settings(device)
    mu_out = np.empty((n, h, w), dtype=np.float32)
    al_out = np.empty((n, h, w), dtype=np.float32)
    ep_out = np.empty((n, h, w), dtype=np.float32)
    tot_out = np.empty((n, h, w), dtype=np.float32)

    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            surf_b = surf[s:e].astype(np.float32)
            met_b = met[s:e].astype(np.float32)
            t2m_raw = np.where(np.isfinite(met_b[:, 0]), met_b[:, 0], 30.0).astype(np.float32)
            t2m_t = torch.from_numpy(t2m_raw).to(device)

            mus, vars_ = [], []
            for model, norm in models_and_norms:
                x_n = np.nan_to_num(
                    (surf_b - norm.surf_mean[None, :, None, None]) / norm.surf_std[None, :, None, None],
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).astype(np.float32)
                m_n = np.nan_to_num(
                    (met_b - norm.met_mean[None, :]) / norm.met_std[None, :],
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).astype(np.float32)
                x_t = torch.from_numpy(x_n).to(device)
                m_t = torch.from_numpy(m_n).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mu, logvar = model(x_t, m_t, t2m_c=t2m_t)
                mus.append(mu.float().squeeze(1).cpu().numpy())
                vars_.append(logvar.float().exp().squeeze(1).cpu().numpy())

            mu_stack = np.stack(mus, axis=0)
            var_stack = np.stack(vars_, axis=0)
            mu_mean = mu_stack.mean(axis=0)
            al_var = var_stack.mean(axis=0)
            ep_var = mu_stack.var(axis=0) if len(models_and_norms) > 1 else np.zeros_like(mu_mean)
            mu_out[s:e] = mu_mean
            al_out[s:e] = np.sqrt(al_var)
            ep_out[s:e] = np.sqrt(ep_var)
            tot_out[s:e] = np.sqrt(al_var + ep_var)

    return {"mu": mu_out, "aleatoric_std": al_out, "epistemic_std": ep_out, "total_std": tot_out}


def _center_disk_mask(shape: tuple[int, int], radius_m: float = 150.0, scale_m: float = 30.0) -> np.ndarray:
    h, w = shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return ((((yy - cy) * scale_m) ** 2 + ((xx - cx) * scale_m) ** 2) <= radius_m**2)


def _select_eval_mask(
    pop: str,
    parcel_mask: np.ndarray,
    valid_mask: np.ndarray,
    dc_excl: np.ndarray,
    lst_c: np.ndarray,
    disk: np.ndarray,
) -> np.ndarray:
    obs_ok = valid_mask & np.isfinite(lst_c)
    if pop == "dc":
        region = parcel_mask == 2
        if not region.any():
            region = disk
        return region & obs_ok
    if pop == "hard_negative":
        region = parcel_mask == 1
        if not region.any():
            region = disk
        m = region & obs_ok & dc_excl
        return m if m.any() else (region & obs_ok)
    return disk & obs_ok & dc_excl


def evaluate_thermal(
    zarr_path: Path,
    model_dir: Path,
    output_dir: Path,
    inventory_path: Path = INVENTORY_DIR / "dc_india.geojson",
    device: str = "auto",
    run_mde: bool = True,
    max_cal_chips: int = 500,
    max_mde_chips: int = 64,
) -> dict[str, Any]:
    """Run counterfactual LST attribution, conformal p-values, placebos, MDE, and energy balance."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = select_device(device)
    fold_models, cv_mode = _load_ensemble(Path(model_dir), dev)
    all_models = list(fold_models.values())

    root = zarr.open_group(str(zarr_path), mode="r")
    scale_m = float(root.attrs.get("scale_m", 30.0))
    chip_ids = np.asarray(root["chip_id"][:])
    pops = np.asarray(root["population"][:])
    metros = np.asarray(root["metro"][:])

    valid_chip = chip_ids != ""
    target_mask = valid_chip & np.isin(pops, ["dc", "hard_negative", "control"])
    bg_all = np.where(valid_chip & (pops == "background"))[0]
    if len(bg_all) > max_cal_chips:
        step = np.linspace(0, len(bg_all) - 1, num=max_cal_chips, dtype=int)
        bg_sel = bg_all[step]
    else:
        bg_sel = bg_all
    sel_idx = np.concatenate([np.where(target_mask)[0], bg_sel])

    surf_sel = np.asarray(root["surf"].get_orthogonal_selection((sel_idx, slice(None), slice(None), slice(None))), dtype=np.float32)
    lst_sel = np.asarray(root["lst_c"].get_orthogonal_selection((sel_idx, slice(None), slice(None))), dtype=np.float32)
    valid_sel = np.asarray(root["valid_mask"].get_orthogonal_selection((sel_idx, slice(None), slice(None))), dtype=bool)
    excl_sel = np.asarray(root["dc_exclusion_mask"].get_orthogonal_selection((sel_idx, slice(None), slice(None))), dtype=bool)
    parcel_sel = np.asarray(root["parcel_mask"].get_orthogonal_selection((sel_idx, slice(None), slice(None))), dtype=np.uint8)
    met_sel = np.asarray(root["met"].get_orthogonal_selection((sel_idx, slice(None))), dtype=np.float32)

    n_sel, _, h, w = surf_sel.shape
    pred_mu = np.empty((n_sel, h, w), dtype=np.float32)
    pred_al = np.empty((n_sel, h, w), dtype=np.float32)
    pred_ep = np.empty((n_sel, h, w), dtype=np.float32)
    pred_tot = np.empty((n_sel, h, w), dtype=np.float32)

    sel_metros = metros[sel_idx]
    if cv_mode == "lomo":
        for m_name in np.unique(sel_metros):
            pos = np.where(sel_metros == m_name)[0]
            pair_list = [fold_models[str(m_name)]] if str(m_name) in fold_models else all_models
            res_m = _predict_chips(pair_list, surf_sel[pos], met_sel[pos], dev)
            pred_mu[pos] = res_m["mu"]
            pred_al[pos] = res_m["aleatoric_std"]
            pred_ep[pos] = res_m["epistemic_std"]
            pred_tot[pos] = res_m["total_std"]
    else:
        res_all = _predict_chips(all_models, surf_sel, met_sel, dev)
        pred_mu, pred_al, pred_ep, pred_tot = res_all["mu"], res_all["aleatoric_std"], res_all["epistemic_std"], res_all["total_std"]

    disk = _center_disk_mask((h, w), radius_m=150.0, scale_m=scale_m)
    rows: list[dict[str, Any]] = []
    for i, z_idx in enumerate(sel_idx):
        pop = str(pops[z_idx])
        m = _select_eval_mask(pop, parcel_sel[i], valid_sel[i], excl_sel[i], lst_sel[i], disk)
        if not m.any():
            continue
        obs_m = float(np.mean(lst_sel[i][m]))
        pre_m = float(np.mean(pred_mu[i][m]))
        rows.append(
            {
                "chip_id": str(chip_ids[z_idx]),
                "population": pop,
                "metro": str(metros[z_idx]),
                "n_valid_px": int(m.sum()),
                "obs_lst_c": round(obs_m, 4),
                "pred_lst_c": round(pre_m, 4),
                "operational_residual_c": round(obs_m - pre_m, 4),
                "aleatoric_std_c": round(float(np.mean(pred_al[i][m])), 4),
                "epistemic_std_c": round(float(np.mean(pred_ep[i][m])), 4),
                "total_std_c": round(float(np.mean(pred_tot[i][m])), 4),
                "t2m_c": round(float(met_sel[i, 0]) if np.isfinite(met_sel[i, 0]) else 30.0, 2),
            }
        )

    all_df = pd.DataFrame(rows)
    if all_df.empty:
        raise RuntimeError("No valid evaluation pixels found across target or calibration chips.")
    all_df.to_csv(out_dir / "placebo_residuals.csv", index=False)

    dc_df = all_df[all_df["population"] == "dc"].copy().reset_index(drop=True)
    wh_resids = all_df.loc[all_df["population"] == "hard_negative", "operational_residual_c"].tolist()
    ctrl_resids = all_df.loc[all_df["population"] == "control", "operational_residual_c"].tolist()
    cal_resids = all_df.loc[all_df["population"] == "background", "operational_residual_c"].tolist()
    dc_resids = dc_df["operational_residual_c"].tolist()

    placebo = placebo_comparison(dc_resids, wh_resids, ctrl_resids)
    cov_ref = ctrl_resids if len(ctrl_resids) > 0 else wh_resids
    conformal_cov = (
        conformal_interval_coverage(np.abs(cal_resids), np.abs(cov_ref), alpha=0.10)
        if len(cal_resids) > 0 and len(cov_ref) > 0
        else {}
    )

    if not dc_df.empty and len(cal_resids) > 0:
        pvals = split_conformal_pvalues(cal_resids, dc_resids, two_sided=False)
        dc_df["conformal_p"] = pvals
        dc_df["bh_fdr_q"] = benjamini_hochberg_fdr(pvals.tolist())
    elif not dc_df.empty:
        dc_df["conformal_p"] = np.nan
        dc_df["bh_fdr_q"] = np.nan

    if not dc_df.empty and Path(inventory_path).exists():
        inv = gpd.read_file(inventory_path)
        join_cols = [c for c in ("site_id", "site_name", "operator", "it_load_mw", "area_m2") if c in inv.columns]
        inv_df = pd.DataFrame(inv[join_cols]).rename(columns={"site_id": "chip_id"})
        dc_df = dc_df.merge(inv_df, on="chip_id", how="left")
        eb_rows = []
        for _, r in dc_df.iterrows():
            mw = r.get("it_load_mw")
            area = r.get("area_m2")
            dt = r.get("operational_residual_c")
            if pd.notna(mw) and float(mw) > 0 and pd.notna(area) and float(area) > 0 and pd.notna(dt):
                eb_rows.append(
                    energy_balance_plausibility(
                        delta_t_c=float(dt),
                        parcel_area_m2=float(area),
                        it_load_mw=float(mw),
                        t_air_k=float(r["t2m_c"]) + 273.15,
                    )
                )
            else:
                eb_rows.append({"q_dc_waste_mw": None, "q_obs_mid_mw": None, "plausibility_ratio_mid": None})
        eb_df = pd.DataFrame(eb_rows)
        for col in ("q_dc_waste_mw", "q_obs_low_mw", "q_obs_high_mw", "q_obs_mid_mw", "plausibility_ratio_mid"):
            if col in eb_df.columns:
                dc_df[col] = eb_df[col]

    dc_df.rename(columns={"chip_id": "site_id"}).to_csv(out_dir / "dc_thermal_sites.csv", index=False)

    plot_placebo_and_decomposition([], [], dc_resids, wh_resids, ctrl_resids, out_dir / "fig_placebo_residuals.png")

    mde_rows: list[dict[str, Any]] = []
    bg_pos = np.where(pops[sel_idx] == "background")[0]
    if run_mde and len(bg_pos) > 0 and len(cal_resids) > 0:
        mde_pos = (
            bg_pos[np.linspace(0, len(bg_pos) - 1, num=max_mde_chips, dtype=int)]
            if len(bg_pos) > max_mde_chips
            else bg_pos
        )

        def _mde_predict(s: np.ndarray, m: np.ndarray) -> np.ndarray:
            return _predict_chips(all_models, s, m, dev)["mu"]

        mde_valid = valid_sel[mde_pos] & excl_sel[mde_pos]
        mde_rows = injection_mde_curve(
            _mde_predict,
            surf_sel[mde_pos],
            met_sel[mde_pos],
            lst_sel[mde_pos],
            mde_valid,
            cal_resids,
            pixel_size_m=scale_m,
        )
        if mde_rows:
            pd.DataFrame(mde_rows).to_csv(out_dir / "mde_curve.csv", index=False)
            plot_mde_curve(mde_rows, out_dir / "fig_mde_curve.png")

    summary = {
        "model_dir": str(model_dir),
        "cv_mode": cv_mode,
        "n_models": len(all_models),
        "n_calibration_bg": len(cal_resids),
        "placebo_comparison": placebo,
        "conformal_interval_90": conformal_cov,
        "n_dc_significant_bh05": int((dc_df["bh_fdr_q"].dropna() <= 0.05).sum()) if "bh_fdr_q" in dc_df else 0,
        "mde_curve": mde_rows,
    }
    (out_dir / "thermal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Thermal evaluation finished -> %s", out_dir)
    return summary


def evaluate_footprint(
    output_dir: Path,
    inventory_path: Path = INVENTORY_DIR / "dc_india.geojson",
    thermal_csv: Path | None = None,
    ee_project: str | None = None,
    years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024),
    skip_gee: bool = False,
) -> dict[str, Any]:
    """Extract 5-D footprint panel (or reuse cached), run did2s event studies, trends & site profiles."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dc_gdf = gpd.read_file(inventory_path)
    panel_csv = out_dir / "annual_footprint_panel.csv"

    if skip_gee and panel_csv.exists():
        panel_df = pd.read_csv(panel_csv)
    else:
        if not init_gee(project_id=ee_project):
            raise SystemExit("Google Earth Engine initialization failed.")
        panel_df = extract_annual_footprint_panel(dc_gdf, years=years)
        panel_df.to_csv(panel_csv, index=False)
        no2_df = extract_cluster_no2(METRO_CENTERS)
        no2_df.to_csv(out_dir / "cluster_no2.csv", index=False)

    outcomes = ("dw_built_ha", "dw_trees_ha", "ndvi", "ndmi", "ntl_avg_rad")
    ev_results = [run_staggered_event_study(panel_df, col) for col in outcomes if col in panel_df.columns]
    (out_dir / "did2s_results.json").write_text(json.dumps(ev_results, indent=2), encoding="utf-8")
    if any(r.get("status") == "success" for r in ev_results):
        plot_event_study(ev_results, out_dir / "fig_event_study.png")

    trend_rows = []
    for metric in ("ndvi", "ntl_avg_rad", "dw_built_ha"):
        if metric not in panel_df.columns:
            continue
        p_vals = []
        sub_rows = []
        for sid, grp in panel_df.groupby("site_id"):
            mk = mann_kendall_theil_sen(grp["year"].tolist(), grp[metric].tolist())
            sub_rows.append({"site_id": sid, "metric": metric, **mk})
            p_vals.append(mk.get("mk_p_value"))
        q_vals = benjamini_hochberg_fdr(p_vals)
        for r, q in zip(sub_rows, q_vals):
            r["bh_fdr_q"] = q
        trend_rows.extend(sub_rows)
    if trend_rows:
        pd.DataFrame(trend_rows).to_csv(out_dir / "site_trends.csv", index=False)

    thermal_df = None
    if thermal_csv is not None and Path(thermal_csv).exists():
        tdf = pd.read_csv(thermal_csv)
        keep = [
            c
            for c in ("site_id", "operational_residual_c", "total_std_c", "conformal_p", "bh_fdr_q", "plausibility_ratio_mid")
            if c in tdf.columns
        ]
        if "site_id" in keep:
            thermal_df = tdf[keep]

    prof = build_site_profile_table(dc_gdf, thermal_df=thermal_df, annual_panel_df=panel_df, out_dir=out_dir)
    logger.info("Footprint evaluation finished -> %s (%d site profiles)", out_dir, len(prof))
    return {"n_sites": int(len(prof)), "n_panel_rows": int(len(panel_df)), "did2s": ev_results}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate trained dcfp models and environmental footprints")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("thermal", help="Run Module A thermal attribution, placebos, MDE, and energy balance")
    pt.add_argument("--zarr", type=Path, required=True)
    pt.add_argument("--model-dir", type=Path, required=True)
    pt.add_argument("--output-dir", type=Path, required=True)
    pt.add_argument("--inventory", type=Path, default=INVENTORY_DIR / "dc_india.geojson")
    pt.add_argument("--device", default="auto")
    pt.add_argument("--no-mde", action="store_true")

    pf = sub.add_parser("footprint", help="Run 5-D GEE footprint extraction, did2s event study, and profiles")
    pf.add_argument("--output-dir", type=Path, required=True)
    pf.add_argument("--inventory", type=Path, default=INVENTORY_DIR / "dc_india.geojson")
    pf.add_argument("--thermal-csv", type=Path, default=None)
    pf.add_argument("--ee-project", default=None)
    pf.add_argument("--skip-gee", action="store_true")

    args = parser.parse_args()
    if args.cmd == "thermal":
        evaluate_thermal(
            zarr_path=args.zarr,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            inventory_path=args.inventory,
            device=args.device,
            run_mde=not args.no_mde,
        )
    else:
        evaluate_footprint(
            output_dir=args.output_dir,
            inventory_path=args.inventory,
            thermal_csv=args.thermal_csv,
            ee_project=args.ee_project,
            skip_gee=args.skip_gee,
        )


if __name__ == "__main__":
    main()
