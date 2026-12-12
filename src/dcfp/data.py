"""PyTorch Datasets, fold standardization, and physics-consistent dihedral augmentations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset


def rotate_wind_uv(u: float, v: float, k90: int, hflip: bool, vflip: bool) -> tuple[float, float]:
    """Transform Eastward `u` (dx>0) and Northward `v` (dy>0) wind components consistently
    under numpy image augmentations: `rot90(k=k90)` on `(H, W)` followed by optional
    `hflip` (flip W/col axis) and `vflip` (flip H/row axis).

    Note: In North-up raster `(row=y_down, col=x_right)`:
    - Increasing col (`+x`) = East (`+u`); increasing row (`+y_down`) = South (`-v`).
    - `np.rot90(img, k=1)` (CCW on matrix, i.e. North rotates to West):
      East (`+u`) -> North (`+v`), North (`+v`) -> West (`-u`), so `(u', v') = (-v, u)`.
    - `hflip` flips East/West (`u -> -u`).
    - `vflip` flips North/South (`v -> -v`).
    """
    u_cur, v_cur = float(u), float(v)
    for _ in range(k90 % 4):
        u_cur, v_cur = -v_cur, u_cur
    if hflip:
        u_cur = -u_cur
    if vflip:
        v_cur = -v_cur
    return u_cur, v_cur


def apply_dihedral_2d(arr: np.ndarray, k90: int, hflip: bool, vflip: bool) -> np.ndarray:
    """Apply `rot90` + optional flips on trailing `(..., H, W)` array."""
    out = np.rot90(arr, k=k90 % 4, axes=(-2, -1))
    if hflip:
        out = np.flip(out, axis=-1)
    if vflip:
        out = np.flip(out, axis=-2)
    return np.ascontiguousarray(out)


@dataclass
class NormStats:
    surf_mean: np.ndarray
    surf_std: np.ndarray
    met_mean: np.ndarray
    met_std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "surf_mean": self.surf_mean.tolist(),
            "surf_std": self.surf_std.tolist(),
            "met_mean": self.met_mean.tolist(),
            "met_std": self.met_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> "NormStats":
        return cls(
            surf_mean=np.asarray(d["surf_mean"], dtype=np.float32),
            surf_std=np.asarray(d["surf_std"], dtype=np.float32),
            met_mean=np.asarray(d["met_mean"], dtype=np.float32),
            met_std=np.asarray(d["met_std"], dtype=np.float32),
        )


def compute_grid30_norm_stats(zarr_path: Path, indices: Sequence[int]) -> NormStats:
    """Compute channel mean/std strictly from valid, DC-excluded pixels in `indices`."""
    root = zarr.open_group(str(zarr_path), mode="r")
    idx_arr = np.asarray(list(indices), dtype=int)
    surf = root["surf"][idx_arr]
    mask = root["valid_mask"][idx_arr] & root["dc_exclusion_mask"][idx_arr]
    met = root["met"][idx_arr]

    c = surf.shape[1]
    surf_mean = np.zeros(c, dtype=np.float32)
    surf_std = np.ones(c, dtype=np.float32)
    for ch in range(c):
        vals = surf[:, ch][mask]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            surf_mean[ch] = float(np.mean(vals))
            sd = float(np.std(vals))
            surf_std[ch] = sd if sd > 1e-6 else 1.0

    met_mean = np.nanmean(met, axis=0).astype(np.float32)
    met_std = np.nanstd(met, axis=0).astype(np.float32)
    met_std = np.where(met_std > 1e-6, met_std, 1.0).astype(np.float32)
    return NormStats(surf_mean=surf_mean, surf_std=surf_std, met_mean=met_mean, met_std=met_std)


class CounterfactualDataset(Dataset):
    """Dataset for Module A counterfactual LST regression from `grid30.zarr`."""

    def __init__(
        self,
        zarr_path: str | Path,
        indices: Sequence[int],
        norm_stats: NormStats,
        augment: bool = False,
        apply_dc_exclusion: bool = True,
        seed: int = 42,
    ):
        self.root = zarr.open_group(str(zarr_path), mode="r")
        self.indices = [int(i) for i in indices]
        self.norm = norm_stats
        self.augment = augment
        self.apply_dc_exclusion = apply_dc_exclusion
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        idx = self.indices[item]
        surf = np.asarray(self.root["surf"][idx], dtype=np.float32)
        lst_c = np.asarray(self.root["lst_c"][idx], dtype=np.float32)
        valid = np.asarray(self.root["valid_mask"][idx], dtype=bool)
        dc_excl = np.asarray(self.root["dc_exclusion_mask"][idx], dtype=bool)
        parcel_mask = np.asarray(self.root["parcel_mask"][idx], dtype=np.uint8)
        met = np.asarray(self.root["met"][idx], dtype=np.float32).copy()

        mask = valid & dc_excl if self.apply_dc_exclusion else valid
        mask = mask & np.isfinite(lst_c)

        if self.augment:
            k90 = int(self.rng.integers(0, 4))
            hflip = bool(self.rng.integers(0, 2))
            vflip = bool(self.rng.integers(0, 2))
            surf = apply_dihedral_2d(surf, k90, hflip, vflip)
            lst_c = apply_dihedral_2d(lst_c, k90, hflip, vflip)
            mask = apply_dihedral_2d(mask, k90, hflip, vflip)
            parcel_mask = apply_dihedral_2d(parcel_mask, k90, hflip, vflip)
            u_new, v_new = rotate_wind_uv(met[4], met[5], k90, hflip, vflip)
            met[4], met[5] = u_new, v_new

        surf_norm = (surf - self.norm.surf_mean[:, None, None]) / self.norm.surf_std[:, None, None]
        surf_norm = np.nan_to_num(surf_norm, nan=0.0, posinf=0.0, neginf=0.0)
        met_norm = np.nan_to_num((met - self.norm.met_mean) / self.norm.met_std, nan=0.0)
        lst_clean = np.nan_to_num(lst_c, nan=0.0)

        return {
            "x": torch.from_numpy(surf_norm),
            "met": torch.from_numpy(met_norm),
            "y": torch.from_numpy(lst_clean[None, ...]),
            "mask": torch.from_numpy(mask[None, ...].astype(np.float32)),
            "parcel_mask": torch.from_numpy(parcel_mask.astype(np.int64)),
            "chip_id": str(self.root["chip_id"][idx]),
            "population": str(self.root["population"][idx]),
            "metro": str(self.root["metro"][idx]),
        }


class DetectionDataset(Dataset):
    """Dataset for Module B 3-class segmentation (`0=other, 1=hard_neg, 2=dc`) on `grid10.zarr`."""

    def __init__(
        self,
        zarr_path: str | Path,
        indices: Sequence[int],
        use_s2: bool = True,
        use_s1: bool = True,
        use_dw: bool = True,
        use_ob: bool = True,
        use_alphaearth: bool = False,
        use_aux: bool = True,
        augment: bool = False,
        seed: int = 42,
    ):
        self.root = zarr.open_group(str(zarr_path), mode="r")
        self.indices = [int(i) for i in indices]
        self.flags = (use_s2, use_s1, use_dw, use_ob, use_alphaearth, use_aux)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        idx = self.indices[item]
        use_s2, use_s1, use_dw, use_ob, use_ae, use_aux = self.flags
        parts = []
        if use_s2:
            parts.append(np.asarray(self.root["s2"][idx], dtype=np.float32))
        if use_s1:
            parts.append(np.asarray(self.root["s1"][idx], dtype=np.float32) / 25.0)
        if use_dw:
            parts.append(np.asarray(self.root["dynamic_world"][idx], dtype=np.float32))
        if use_ob:
            ob = np.asarray(self.root["ob_height"][idx], dtype=np.float32).copy()
            ob[1] = ob[1] / 30.0
            parts.append(ob)
        if use_ae:
            parts.append(np.asarray(self.root["alphaearth"][idx], dtype=np.float32))
        if use_aux:
            aux = np.asarray(self.root["aux"][idx], dtype=np.float32).copy()
            aux[0] = (aux[0] - 30.0) / 10.0
            aux[1] = np.log1p(np.maximum(0.0, aux[1])) / 5.0
            aux[2] = aux[2] / 10.0
            parts.append(aux)

        x = np.nan_to_num(np.concatenate(parts, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(self.root["label"][idx], dtype=np.int64)

        if self.augment:
            k90 = int(self.rng.integers(0, 4))
            hflip = bool(self.rng.integers(0, 2))
            vflip = bool(self.rng.integers(0, 2))
            x = apply_dihedral_2d(x, k90, hflip, vflip)
            y = apply_dihedral_2d(y, k90, hflip, vflip)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "chip_id": str(self.root["chip_id"][idx]),
            "metro": str(self.root["metro"][idx]),
        }


class TemporalChangeDataset(Dataset):
    """Dataset for Module C annual Siamese construction-timing change detection."""

    def __init__(self, zarr_path: str | Path, indices: Sequence[int]):
        self.root = zarr.open_group(str(zarr_path), mode="r")
        self.indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        idx = self.indices[item]
        x_t0 = np.nan_to_num(np.asarray(self.root["x_t0"][idx], dtype=np.float32), nan=0.0)
        x_t1 = np.nan_to_num(np.asarray(self.root["x_t1"][idx], dtype=np.float32), nan=0.0)
        change_mask = np.asarray(self.root["change_mask"][idx], dtype=np.float32)
        height_delta = np.nan_to_num(np.asarray(self.root["height_delta"][idx], dtype=np.float32), nan=0.0)
        return {
            "x0": torch.from_numpy(x_t0),
            "x1": torch.from_numpy(x_t1),
            "change_mask": torch.from_numpy(change_mask[None, ...]),
            "height_delta": torch.from_numpy(height_delta[None, ...]),
        }
