"""YAML-driven training entry point for Modules A, B, C, and LightGBM baseline."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
import zarr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from dcfp.data import (
    CounterfactualDataset,
    DetectionDataset,
    TemporalChangeDataset,
    compute_grid30_norm_stats,
    load_grid30_cache,
)
from dcfp.models import (
    CounterfactualUNet,
    DCDetector,
    LightGBMCounterfactual,
    SiameseChangeNet,
    dice_focal_loss,
    gaussian_nll,
)
from dcfp.sampling import lomo_splits, spatial_block_splits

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


def _loader_kwargs(device: torch.device, cfg: dict[str, Any]) -> dict[str, Any]:
    req_nw = int(cfg.get("num_workers", 2 if device.type == "cuda" else 0))
    nw = min(req_nw, os.cpu_count() or 1) if req_nw > 0 else 0
    kw: dict[str, Any] = {"num_workers": nw, "pin_memory": device.type == "cuda"}
    if nw > 0:
        kw["persistent_workers"] = True
    return kw


def _amp_settings(device: torch.device) -> tuple[bool, torch.dtype, torch.amp.GradScaler | None]:
    if device.type != "cuda":
        return False, torch.float32, None
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, None
    return True, torch.float16, torch.amp.GradScaler("cuda")


def _eval_counterfactual(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    sq_err = 0.0
    abs_err = 0.0
    n_px = 0.0
    nll_sum = 0.0
    in_90 = 0.0
    ys = []
    non_block = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=non_block)
            met = batch["met"].to(device, non_blocking=non_block)
            t2m_c = batch["t2m_c"].to(device, non_blocking=non_block)
            y = batch["y"].to(device, non_blocking=non_block)
            m = batch["mask"].to(device, non_blocking=non_block)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mu, logvar = model(x, met, t2m_c=t2m_c)
            mu_f, logvar_f = mu.float(), logvar.float()
            nll_sum += float(gaussian_nll(mu_f, logvar_f, y, m, beta=beta).item()) * float(m.sum().item())
            diff = y - mu_f
            sq_err += float(((diff**2) * m).sum().item())
            abs_err += float((diff.abs() * m).sum().item())
            std = (0.5 * logvar_f).exp()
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

    latlon = np.asarray(root["latlon"][:]) if "latlon" in root else np.zeros((len(chip_ids), 2), dtype=np.float32)

    # Strictly exclude DCs from training & validation loss; keep only non-DC chips
    non_dc_idx = np.where((pops != "dc") & (chip_ids != ""))[0]
    meta_df = pd.DataFrame(
        {
            "idx": non_dc_idx,
            "metro": metros[non_dc_idx],
            "population": pops[non_dc_idx],
            "lat": latlon[non_dc_idx, 0],
            "lon": latlon[non_dc_idx, 1],
        }
    )

    folds: list[tuple[str, np.ndarray, np.ndarray]]
    cv_mode = str(cfg.get("cv_mode", "single"))
    if cv_mode == "lomo":
        folds = [(m, non_dc_idx[tr], non_dc_idx[va]) for m, tr, va in lomo_splits(meta_df, min_val_rows=1)]
    elif cv_mode == "spatial_block":
        folds = [
            (f, non_dc_idx[tr], non_dc_idx[va])
            for f, tr, va in spatial_block_splits(
                meta_df,
                n_splits=int(cfg.get("n_folds", 5)),
                block_km=float(cfg.get("block_km", 8.0)),
                seed=int(cfg.get("seed", 42)),
            )
        ]
    else:
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        perm = rng.permutation(non_dc_idx)
        n_val = max(1, int(0.2 * len(perm)))
        folds = [("single_split", perm[n_val:], perm[:n_val])]

    dl_kw = _loader_kwargs(device, cfg)
    use_amp, amp_dtype, scaler = _amp_settings(device)
    non_block = device.type == "cuda"

    preload = bool(cfg.get("preload_ram", device.type == "cuda"))
    cache = load_grid30_cache(zarr_path) if preload else None
    if cache is not None:
        logger.info("Preloaded Grid-30 cube into RAM (%d chips, %.2f GB surf float16)", len(cache.chip_ids), cache.surf.nbytes / 1e9)

    resume = bool(cfg.get("resume", True))
    metrics_file = out_dir / "metrics.json"
    done_map: dict[str, Any] = {}
    if resume and metrics_file.exists():
        try:
            prev = json.loads(metrics_file.read_text(encoding="utf-8"))
            done_map = {f["fold"]: f for f in prev.get("folds", []) if "fold" in f}
        except Exception:
            done_map = {}

    fold_results = []
    logged_params = False
    for fold_name, tr_idx, va_idx in folds:
        ckpt_path = out_dir / f"model_{fold_name}.pt"
        if resume and fold_name in done_map and ckpt_path.exists():
            logger.info("[%s] Resuming: skipping completed fold found in metrics.json + %s", fold_name, ckpt_path.name)
            fold_results.append(done_map[fold_name])
            continue

        norm = compute_grid30_norm_stats(zarr_path, tr_idx, cache=cache)
        tr_ds = CounterfactualDataset(zarr_path, tr_idx, norm, augment=True, apply_dc_exclusion=True, seed=int(cfg.get("seed", 42)), cache=cache)
        va_ds = CounterfactualDataset(zarr_path, va_idx, norm, augment=False, apply_dc_exclusion=True, cache=cache)
        bs = int(cfg.get("batch_size", 8))
        tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, **dl_kw)
        va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False, **dl_kw)

        model = CounterfactualUNet(
            in_chans=int(cfg.get("in_chans", 16)),
            met_dim=int(cfg.get("met_dim", 8)),
            encoder=str(cfg.get("encoder", "scratch")),
            base_ch=int(cfg.get("base_ch", 32)),
            pretrained=bool(cfg.get("pretrained", False)),
            lora_r=int(cfg.get("lora_r", 8)),
            anchor_t2m=bool(cfg.get("anchor_t2m", False)),
        ).to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not logged_params:
            n_train_p = sum(p.numel() for p in trainable) / 1e6
            n_total_p = sum(p.numel() for p in model.parameters()) / 1e6
            logger.info("[%s] Trainable params: %.2fM / %.2fM total", cfg.get("encoder", "scratch"), n_train_p, n_total_p)
            logged_params = True
        lr = float(cfg.get("lr", 3e-4))
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        epochs = int(cfg.get("epochs", 5))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.01)
        beta = float(cfg.get("beta_nll", 0.5))
        patience = int(cfg.get("early_stop_patience", 0))
        min_epochs = min(epochs, int(cfg.get("min_epochs", 10)))

        history = []
        best_val_rmse = float("inf")
        best_metrics: dict[str, float] = {}
        no_improve = 0

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss_sum, tr_px = 0.0, 0.0
            for batch in tr_loader:
                x = batch["x"].to(device, non_blocking=non_block)
                met = batch["met"].to(device, non_blocking=non_block)
                t2m_c = batch["t2m_c"].to(device, non_blocking=non_block)
                y = batch["y"].to(device, non_blocking=non_block)
                m = batch["mask"].to(device, non_blocking=non_block)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mu, logvar = model(x, met, t2m_c=t2m_c)
                loss = gaussian_nll(mu.float(), logvar.float(), y, m, beta=beta)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                    opt.step()
                px = float(m.sum().item())
                tr_loss_sum += float(loss.item()) * px
                tr_px += px

            scheduler.step()
            val_m = _eval_counterfactual(model, va_loader, device, beta=beta, use_amp=use_amp, amp_dtype=amp_dtype)
            tr_loss = tr_loss_sum / max(1.0, tr_px)
            history.append({"epoch": ep, "train_nll": round(tr_loss, 4), **{f"val_{k}": round(v, 4) for k, v in val_m.items()}})
            logger.info("[%s ep %d/%d] train_nll=%.4f val_rmse=%.3f val_r2=%.3f cov90=%.3f", fold_name, ep, epochs, tr_loss, val_m["rmse"], val_m["r2"], val_m["cov90"])
            if np.isfinite(val_m["rmse"]) and val_m["rmse"] < best_val_rmse - 1e-4:
                best_val_rmse = val_m["rmse"]
                best_metrics = val_m
                no_improve = 0
                torch.save({"model": model.state_dict(), "norm": norm.to_dict(), "cfg": cfg}, ckpt_path)
            else:
                no_improve += 1

            if patience > 0 and ep >= min_epochs and no_improve >= patience:
                logger.info("[%s] Early stopping at ep %d (best val_rmse=%.3f)", fold_name, ep, best_val_rmse)
                break

        if not ckpt_path.exists():
            torch.save({"model": model.state_dict(), "norm": norm.to_dict(), "cfg": cfg}, ckpt_path)
            best_metrics = history[-1] if history else {}

        fold_results.append({"fold": fold_name, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "best": best_metrics, "history": history})
        metrics_file.write_text(
            json.dumps({"module": "A_counterfactual", "device": str(device), "folds": fold_results}, indent=2),
            encoding="utf-8",
        )
        del model, opt, scheduler, tr_loader, va_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {"module": "A_counterfactual", "device": str(device), "folds": fold_results}


def _train_module_a_lgbm(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    pops = np.asarray(root["population"][:])
    chip_ids = np.asarray(root["chip_id"][:])
    non_dc_idx = np.where((pops != "dc") & (chip_ids != ""))[0]

    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(non_dc_idx)
    n_val = max(1, int(0.2 * len(perm)))
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    surf_arr = root["surf"]
    met_arr = root["met"]
    lst_arr = root["lst_c"]
    valid_arr = root["valid_mask"]
    excl_arr = root["dc_exclusion_mask"]

    max_pixels = int(cfg.get("max_pixels", 200_000))
    # Cap training scan to <=400 random chips (~6.5M px) in 32-chip batches to keep RAM < 400 MB
    tr_scan = tr_idx[: min(len(tr_idx), 400)]
    x_chunks, y_chunks = [], []
    collected = 0
    for start in range(0, len(tr_scan), 32):
        b_idx = tr_scan[start : start + 32]
        surf_b = np.asarray(surf_arr.get_orthogonal_selection((b_idx, slice(None), slice(None), slice(None))), dtype=np.float32)
        met_b = np.asarray(met_arr.get_orthogonal_selection((b_idx, slice(None))), dtype=np.float32)
        lst_b = np.asarray(lst_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=np.float32)
        mask_b = np.asarray(valid_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=bool) & np.asarray(
            excl_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=bool
        )
        xb, yb = LightGBMCounterfactual._flatten_chips(surf_b, met_b, lst_b, mask_b)
        if len(yb) > 0:
            x_chunks.append(xb)
            y_chunks.append(yb)
            collected += len(yb)
        if collected >= max_pixels * 3:
            break

    x_tr = np.concatenate(x_chunks, axis=0)
    y_tr = np.concatenate(y_chunks, axis=0)
    if len(y_tr) > max_pixels:
        sel = rng.choice(len(y_tr), size=max_pixels, replace=False)
        x_tr, y_tr = x_tr[sel], y_tr[sel]

    model = LightGBMCounterfactual(
        n_estimators=int(cfg.get("n_estimators", 300)),
        max_pixels=max_pixels,
        seed=seed,
    )
    model.model.fit(x_tr, y_tr)
    del x_tr, y_tr, x_chunks, y_chunks

    # Evaluate validation chips in 32-chip chunks
    sq_err = abs_err = y_sum = y_sq_sum = 0.0
    n_px = 0
    for start in range(0, len(va_idx), 32):
        b_idx = va_idx[start : start + 32]
        surf_b = np.asarray(surf_arr.get_orthogonal_selection((b_idx, slice(None), slice(None), slice(None))), dtype=np.float32)
        met_b = np.asarray(met_arr.get_orthogonal_selection((b_idx, slice(None))), dtype=np.float32)
        lst_b = np.asarray(lst_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=np.float32)
        mask_b = (
            np.asarray(valid_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=bool)
            & np.asarray(excl_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=bool)
            & np.isfinite(lst_b)
        )
        if not mask_b.any():
            continue
        pred_b = model.predict(surf_b, met_b)
        y_m = lst_b[mask_b].astype(np.float64)
        diff = y_m - pred_b[mask_b].astype(np.float64)
        sq_err += float(np.dot(diff, diff))
        abs_err += float(np.abs(diff).sum())
        y_sum += float(y_m.sum())
        y_sq_sum += float(np.dot(y_m, y_m))
        n_px += int(len(y_m))

    rmse = float(np.sqrt(sq_err / max(1, n_px)))
    mae = float(abs_err / max(1, n_px))
    ss_tot = max(0.0, y_sq_sum - (y_sum * y_sum) / max(1, n_px))
    r2 = 1.0 - sq_err / ss_tot if ss_tot > 1e-8 else 0.0
    logger.info("[LightGBM] val_rmse=%.3f val_mae=%.3f val_r2=%.3f (n_px=%d)", rmse, mae, r2, n_px)
    return {"module": "A_lgbm", "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "val_rmse": rmse, "val_mae": mae, "val_r2": r2}


def _train_module_b(cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    chip_ids = np.asarray(root["chip_id"][:])
    pops = np.asarray(root["population"][:])
    valid_idx = np.where(chip_ids != "")[0]
    rng = np.random.default_rng(int(cfg.get("seed", 42)))

    tr_parts, va_parts = [], []
    for pop_val in np.unique(pops[valid_idx]):
        sub = valid_idx[pops[valid_idx] == pop_val]
        perm = rng.permutation(sub)
        if len(perm) < 2:
            tr_parts.append(perm)
        else:
            n_v = max(1, int(0.2 * len(perm)))
            va_parts.append(perm[:n_v])
            tr_parts.append(perm[n_v:])
    tr_idx = np.concatenate(tr_parts)
    va_idx = np.concatenate(va_parts) if va_parts else tr_idx[-1:]

    mods = cfg.get("modalities", {})
    tr_ds = DetectionDataset(zarr_path, tr_idx, augment=True, **mods)
    va_ds = DetectionDataset(zarr_path, va_idx, augment=False, **mods)
    in_chans = int(tr_ds[0]["x"].shape[0])
    dl_kw = _loader_kwargs(device, cfg)

    tr_pops = pops[tr_idx]
    pop_counts = {p: int((tr_pops == p).sum()) for p in np.unique(tr_pops)}
    sample_weights = np.array([1.0 / max(1, pop_counts[p]) for p in tr_pops], dtype=np.float64)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(tr_idx), replacement=True)
    bs = int(cfg.get("batch_size", 4))
    tr_loader = DataLoader(tr_ds, batch_size=bs, sampler=sampler, **dl_kw)
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False, **dl_kw)

    model = DCDetector(
        in_chans=in_chans,
        encoder=str(cfg.get("encoder", "scratch")),
        pretrained=bool(cfg.get("pretrained", True)),
    ).to(device)
    lr = float(cfg.get("lr", 3e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp, amp_dtype, scaler = _amp_settings(device)
    non_block = device.type == "cuda"

    epochs = int(cfg.get("epochs", 5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.01)
    patience = int(cfg.get("early_stop_patience", 0))
    best_score = -1.0
    no_improve = 0
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for b in tr_loader:
            x = b["x"].to(device, non_blocking=non_block)
            y = b["y"].to(device, non_blocking=non_block)
            has_dc = (y == 2).flatten(1).any(dim=1).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x)
            loss = dice_focal_loss(out["logits"].float(), y) + 0.5 * F.binary_cross_entropy_with_logits(
                out["chip_dc_logit"].float(), has_dc
            )
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            tr_loss += float(loss.item())
        scheduler.step()
        model.eval()
        va_loss, dc_inter, dc_union = 0.0, 0.0, 0.0
        chip_scores, chip_targets = [], []
        with torch.no_grad():
            for b in va_loader:
                x = b["x"].to(device, non_blocking=non_block)
                y = b["y"].to(device, non_blocking=non_block)
                has_dc = (y == 2).flatten(1).any(dim=1).float()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(x)
                va_loss += float(
                    (
                        dice_focal_loss(out["logits"].float(), y)
                        + 0.5 * F.binary_cross_entropy_with_logits(out["chip_dc_logit"].float(), has_dc)
                    ).item()
                )
                pred = out["logits"].argmax(dim=1)
                dc_inter += float(((pred == 2) & (y == 2)).sum().item())
                dc_union += float(((pred == 2) | (y == 2)).sum().item())
                chip_scores.append(out["chip_dc_score"].detach().float().cpu().numpy())
                chip_targets.append(has_dc.cpu().numpy())
        iou_dc = dc_inter / max(1.0, dc_union)
        y_chip = np.concatenate(chip_targets) if chip_targets else np.array([])
        s_chip = np.concatenate(chip_scores) if chip_scores else np.array([])
        if len(np.unique(y_chip)) >= 2:
            chip_auroc = float(roc_auc_score(y_chip, s_chip))
            chip_ap = float(average_precision_score(y_chip, s_chip))
        else:
            chip_auroc = float("nan")
            chip_ap = float("nan")
        tr_avg = tr_loss / max(1, len(tr_loader))
        va_avg = va_loss / max(1, len(va_loader))
        logger.info(
            "[detector ep %d/%d] train_loss=%.4f val_loss=%.4f val_dc_iou=%.4f val_chip_auroc=%.3f val_chip_ap=%.3f",
            ep,
            epochs,
            tr_avg,
            va_avg,
            iou_dc,
            chip_auroc,
            chip_ap,
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": tr_avg,
                "val_loss": va_avg,
                "val_dc_iou": iou_dc,
                "val_chip_auroc": chip_auroc,
                "val_chip_ap": chip_ap,
            }
        )
        score = iou_dc + 0.25 * (chip_ap if np.isfinite(chip_ap) else 0.0)
        if score > best_score + 1e-4:
            best_score = score
            no_improve = 0
            torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "detector.pt")
        else:
            no_improve += 1
        if patience > 0 and ep >= min(epochs, 10) and no_improve >= patience:
            logger.info("[detector] Early stopping at ep %d (best score=%.4f)", ep, best_score)
            break

    del model, opt, scheduler, tr_loader, va_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"module": "B_detector", "in_chans": in_chans, "history": history}


def _train_module_c(cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    zarr_path = Path(cfg["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r")
    n = len(root["x_t0"])
    idx = np.arange(n)
    ds = TemporalChangeDataset(zarr_path, idx)
    loader = DataLoader(ds, batch_size=int(cfg.get("batch_size", 4)), shuffle=True, **_loader_kwargs(device, cfg))
    model = SiameseChangeNet(in_chans=int(ds[0]["x0"].shape[0])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 3e-4)))
    bce = torch.nn.BCEWithLogitsLoss()
    epochs = int(cfg.get("epochs", 5))
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for b in loader:
            opt.zero_grad(set_to_none=True)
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
