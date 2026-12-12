"""YAML-driven training entry point for Modules A, B, C, and LightGBM baseline."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
import zarr
from torch.utils.data import DataLoader

from dcfp.data import (
    CounterfactualDataset,
    DetectionDataset,
    TemporalChangeDataset,
    compute_grid30_norm_stats,
)
from dcfp.models import (
    CounterfactualUNet,
    DCDetector,
    LightGBMCounterfactual,
    SiameseChangeNet,
    dice_focal_loss,
    gaussian_nll,
)
from dcfp.sampling import lomo_splits

logger = logging.getLogger(__name__)


def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_counterfactual(model: torch.nn.Module, loader: DataLoader, device: torch.device, beta: float) -> dict[str, float]:
    model.eval()
    sq_err = 0.0
    abs_err = 0.0
    n_px = 0.0
    nll_sum = 0.0
    in_90 = 0.0
    ys = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            met = batch["met"].to(device)
            y = batch["y"].to(device)
            m = batch["mask"].to(device)
            mu, logvar = model(x, met)
            nll_sum += float(gaussian_nll(mu, logvar, y, m, beta=beta).item()) * float(m.sum().item())
            diff = y - mu
            sq_err += float(((diff**2) * m).sum().item())
            abs_err += float((diff.abs() * m).sum().item())
            std = (0.5 * logvar).exp()
            in_90 += float((((diff.abs() <= 1.64485 * std).float()) * m).sum().item())
            n_px += float(m.sum().item())
            sel = m > 0.5
            ys.append(y[sel].cpu().numpy())

    if n_px < 1.0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "nll": float("nan"), "cov90": float("nan")}
    y_all = np.concatenate(ys)
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r2 = 1.0 - sq_err / ss_tot if ss_tot > 1e-8 else 0.0
    return {
        "rmse": float(np.sqrt(sq_err / n_px)),
        "mae": float(abs_err / n_px),
        "r2": float(r2),
        "nll": float(nll_sum / n_px),
        "cov90": float(in_90 / n_px),
    }


def _train_module_a_torch(cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    pops = np.asarray(root["population"][:])
    metros = np.asarray(root["metro"][:])
    chip_ids = np.asarray(root["chip_id"][:])

    # Strictly exclude DCs from training & validation loss; keep only non-DC chips
    non_dc_idx = np.where((pops != "dc") & (chip_ids != ""))[0]
    meta_df = pd.DataFrame({"idx": non_dc_idx, "metro": metros[non_dc_idx], "population": pops[non_dc_idx]})

    folds: list[tuple[str, np.ndarray, np.ndarray]]
    if cfg.get("cv_mode", "single") == "lomo":
        folds = [(m, non_dc_idx[tr], non_dc_idx[va]) for m, tr, va in lomo_splits(meta_df, min_val_rows=1)]
    else:
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        perm = rng.permutation(non_dc_idx)
        n_val = max(1, int(0.2 * len(perm)))
        folds = [("single_split", perm[n_val:], perm[:n_val])]

    fold_results = []
    for fold_name, tr_idx, va_idx in folds:
        norm = compute_grid30_norm_stats(zarr_path, tr_idx)
        tr_ds = CounterfactualDataset(zarr_path, tr_idx, norm, augment=True, apply_dc_exclusion=True, seed=int(cfg.get("seed", 42)))
        va_ds = CounterfactualDataset(zarr_path, va_idx, norm, augment=False, apply_dc_exclusion=True)
        bs = int(cfg.get("batch_size", 8))
        tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False)

        model = CounterfactualUNet(
            in_chans=int(cfg.get("in_chans", 16)),
            met_dim=int(cfg.get("met_dim", 8)),
            encoder=str(cfg.get("encoder", "scratch")),
            base_ch=int(cfg.get("base_ch", 32)),
            pretrained=bool(cfg.get("pretrained", False)),
            lora_r=int(cfg.get("lora_r", 8)),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 3e-4)), weight_decay=1e-4)
        beta = float(cfg.get("beta_nll", 0.5))
        epochs = int(cfg.get("epochs", 5))

        history = []
        best_val_rmse = float("inf")
        best_metrics: dict[str, float] = {}
        ckpt_path = out_dir / f"model_{fold_name}.pt"

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss_sum, tr_px = 0.0, 0.0
            for batch in tr_loader:
                x = batch["x"].to(device)
                met = batch["met"].to(device)
                y = batch["y"].to(device)
                m = batch["mask"].to(device)
                opt.zero_grad()
                mu, logvar = model(x, met)
                loss = gaussian_nll(mu, logvar, y, m, beta=beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                px = float(m.sum().item())
                tr_loss_sum += float(loss.item()) * px
                tr_px += px

            val_m = _eval_counterfactual(model, va_loader, device, beta=beta)
            tr_loss = tr_loss_sum / max(1.0, tr_px)
            history.append({"epoch": ep, "train_nll": round(tr_loss, 4), **{f"val_{k}": round(v, 4) for k, v in val_m.items()}})
            logger.info("[%s ep %d/%d] train_nll=%.4f val_rmse=%.3f val_r2=%.3f cov90=%.3f", fold_name, ep, epochs, tr_loss, val_m["rmse"], val_m["r2"], val_m["cov90"])
            if np.isfinite(val_m["rmse"]) and val_m["rmse"] < best_val_rmse:
                best_val_rmse = val_m["rmse"]
                best_metrics = val_m
                torch.save({"model": model.state_dict(), "norm": norm.to_dict(), "cfg": cfg}, ckpt_path)

        if not ckpt_path.exists():
            torch.save({"model": model.state_dict(), "norm": norm.to_dict(), "cfg": cfg}, ckpt_path)
            best_metrics = history[-1] if history else {}

        fold_results.append({"fold": fold_name, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "best": best_metrics, "history": history})

    return {"module": "A_counterfactual", "device": str(device), "folds": fold_results}


def _train_module_a_lgbm(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    pops = np.asarray(root["population"][:])
    chip_ids = np.asarray(root["chip_id"][:])
    non_dc_idx = np.where((pops != "dc") & (chip_ids != ""))[0]

    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    perm = rng.permutation(non_dc_idx)
    n_val = max(1, int(0.2 * len(perm)))
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    surf_tr = np.asarray(root["surf"][tr_idx], dtype=np.float32)
    met_tr = np.asarray(root["met"][tr_idx], dtype=np.float32)
    lst_tr = np.asarray(root["lst_c"][tr_idx], dtype=np.float32)
    mask_tr = np.asarray(root["valid_mask"][tr_idx] & root["dc_exclusion_mask"][tr_idx], dtype=bool)

    model = LightGBMCounterfactual(
        n_estimators=int(cfg.get("n_estimators", 200)),
        max_pixels=int(cfg.get("max_pixels", 150_000)),
        seed=int(cfg.get("seed", 42)),
    ).fit(surf_tr, met_tr, lst_tr, mask_tr)

    surf_va = np.asarray(root["surf"][va_idx], dtype=np.float32)
    met_va = np.asarray(root["met"][va_idx], dtype=np.float32)
    lst_va = np.asarray(root["lst_c"][va_idx], dtype=np.float32)
    mask_va = np.asarray(root["valid_mask"][va_idx] & root["dc_exclusion_mask"][va_idx], dtype=bool) & np.isfinite(lst_va)

    pred_va = model.predict(surf_va, met_va)
    diff = lst_va[mask_va] - pred_va[mask_va]
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    ss_tot = float(np.sum((lst_va[mask_va] - np.mean(lst_va[mask_va])) ** 2))
    r2 = 1.0 - float(np.sum(diff**2)) / ss_tot if ss_tot > 1e-8 else 0.0
    logger.info("[LightGBM] val_rmse=%.3f val_mae=%.3f val_r2=%.3f", rmse, mae, r2)
    return {"module": "A_lgbm", "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "val_rmse": rmse, "val_mae": mae, "val_r2": r2}


def _train_module_b(cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    chip_ids = np.asarray(root["chip_id"][:])
    valid_idx = np.where(chip_ids != "")[0]
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    perm = rng.permutation(valid_idx)
    n_val = max(1, int(0.2 * len(perm)))
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    mods = cfg.get("modalities", {})
    tr_ds = DetectionDataset(zarr_path, tr_idx, augment=True, **mods)
    va_ds = DetectionDataset(zarr_path, va_idx, augment=False, **mods)
    in_chans = int(tr_ds[0]["x"].shape[0])
    tr_loader = DataLoader(tr_ds, batch_size=int(cfg.get("batch_size", 4)), shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=int(cfg.get("batch_size", 4)), shuffle=False)

    model = DCDetector(in_chans=in_chans, encoder=str(cfg.get("encoder", "scratch"))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 3e-4)), weight_decay=1e-4)

    epochs = int(cfg.get("epochs", 5))
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for b in tr_loader:
            opt.zero_grad()
            out = model(b["x"].to(device))
            loss = dice_focal_loss(out["logits"], b["y"].to(device))
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())
        model.eval()
        va_loss, dc_inter, dc_union = 0.0, 0.0, 0.0
        with torch.no_grad():
            for b in va_loader:
                y = b["y"].to(device)
                out = model(b["x"].to(device))
                va_loss += float(dice_focal_loss(out["logits"], y).item())
                pred = out["logits"].argmax(dim=1)
                dc_inter += float(((pred == 2) & (y == 2)).sum().item())
                dc_union += float(((pred == 2) | (y == 2)).sum().item())
        iou_dc = dc_inter / max(1.0, dc_union)
        history.append({"epoch": ep, "train_loss": tr_loss / max(1, len(tr_loader)), "val_loss": va_loss / max(1, len(va_loader)), "val_dc_iou": iou_dc})
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "detector.pt")
    return {"module": "B_detector", "in_chans": in_chans, "history": history}


def _train_module_c(cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    n = len(root["x_t0"])
    idx = np.arange(n)
    ds = TemporalChangeDataset(zarr_path, idx)
    loader = DataLoader(ds, batch_size=int(cfg.get("batch_size", 4)), shuffle=True)
    model = SiameseChangeNet(in_chans=int(ds[0]["x0"].shape[0])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 3e-4)))
    bce = torch.nn.BCEWithLogitsLoss()
    epochs = int(cfg.get("epochs", 5))
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for b in loader:
            opt.zero_grad()
            out = model(b["x0"].to(device), b["x1"].to(device))
            loss = bce(out["change_logits"], b["change_mask"].to(device)) + 0.1 * torch.nn.functional.smooth_l1_loss(out["height_delta"], b["height_delta"].to(device))
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        history.append({"epoch": ep, "loss": ep_loss / max(1, len(loader))})
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "siamese_change.pt")
    return {"module": "C_change", "history": history}


def run_from_config(
    cfg_path: Path,
    zarr_override: str | None = None,
    output_dir_override: str | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if zarr_override:
        cfg["zarr_path"] = zarr_override
    if output_dir_override:
        cfg["output_dir"] = output_dir_override
    set_seed(int(cfg.get("seed", 42)))
    device = select_device(str(cfg.get("device", "auto")))
    run_name = cfg.get("run_name", cfg_path.stem)
    out_dir = Path(cfg.get("output_dir", f"outputs/{run_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    task = cfg["task"]
    if task == "module_a_torch":
        res = _train_module_a_torch(cfg, out_dir, device)
    elif task == "module_a_lgbm":
        res = _train_module_a_lgbm(cfg, out_dir)
    elif task == "module_b":
        res = _train_module_b(cfg, out_dir, device)
    elif task == "module_c":
        res = _train_module_c(cfg, out_dir, device)
    else:
        raise ValueError(f"Unknown task in config: {task}")

    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    logger.info("Saved metrics -> %s", out_dir / "metrics.json")
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train dcfp modules from YAML config")
    parser.add_argument("config", type=Path)
    parser.add_argument("--zarr", default=None, help="Optional override for zarr_path")
    parser.add_argument("--output-dir", default=None, help="Optional override for output_dir")
    args = parser.parse_args()
    run_from_config(args.config, zarr_override=args.zarr, output_dir_override=args.output_dir)


if __name__ == "__main__":
    main()
