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


@dataclass
class Grid30Cache:
    """In-memory cache of `grid30.zarr` (`surf` stored in float16 ~2.3 GB for 4,478 chips)."""

    surf: np.ndarray
    lst_c: np.ndarray
    valid_mask: np.ndarray
    dc_exclusion_mask: np.ndarray
    parcel_mask: np.ndarray
    met: np.ndarray
    chip_ids: list[str]
    populations: list[str]
    metros: list[str]


def load_grid30_cache(zarr_path: str | Path, batch_size: int = 128) -> Grid30Cache:
    """Load `grid30.zarr` once in chunked slices into a compact RAM cache."""
    root = zarr.open_group(str(zarr_path), mode="r")
    n = int(root["surf"].shape[0])
    _, c, h, w = root["surf"].shape
    m_dim = int(root["met"].shape[1])

    surf = np.empty((n, c, h, w), dtype=np.float16)
    lst_c = np.empty((n, h, w), dtype=np.float32)
    valid_mask = np.empty((n, h, w), dtype=bool)
    dc_excl = np.empty((n, h, w), dtype=bool)
    parcel_mask = np.empty((n, h, w), dtype=np.uint8)
    met = np.empty((n, m_dim), dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        surf_f = np.asarray(root["surf"][s:e], dtype=np.float32)
        surf[s:e] = np.clip(surf_f, -65000.0, 65000.0).astype(np.float16)
        lst_c[s:e] = np.asarray(root["lst_c"][s:e], dtype=np.float32)
        valid_mask[s:e] = np.asarray(root["valid_mask"][s:e], dtype=bool)
        dc_excl[s:e] = np.asarray(root["dc_exclusion_mask"][s:e], dtype=bool)
        parcel_mask[s:e] = np.asarray(root["parcel_mask"][s:e], dtype=np.uint8)
        met[s:e] = np.asarray(root["met"][s:e], dtype=np.float32)

    return Grid30Cache(
        surf=surf,
        lst_c=lst_c,
        valid_mask=valid_mask,
        dc_exclusion_mask=dc_excl,
        parcel_mask=parcel_mask,
        met=met,
        chip_ids=[str(x) for x in root["chip_id"][:]],
        populations=[str(x) for x in root["population"][:]],
        metros=[str(x) for x in root["metro"][:]],
    )


def compute_grid30_norm_stats(
    zarr_path: Path,
    indices: Sequence[int],
    max_chips: int = 512,
    batch_size: int = 64,
    cache: Grid30Cache | None = None,
) -> NormStats:
    """Compute channel mean/std in low-RAM batches from valid, DC-excluded pixels."""
    idx_arr = np.asarray(list(indices), dtype=int)
    if len(idx_arr) > max_chips:
        step = np.linspace(0, len(idx_arr) - 1, num=max_chips, dtype=int)
        idx_arr = idx_arr[step]

    if cache is not None:
        c = int(cache.surf.shape[1])
    else:
        root = zarr.open_group(str(zarr_path), mode="r")
        surf_arr = root["surf"]
        valid_arr = root["valid_mask"]
        excl_arr = root["dc_exclusion_mask"]
        met_arr = root["met"]
        c = int(surf_arr.shape[1])

    ch_sum = np.zeros(c, dtype=np.float64)
    ch_sq = np.zeros(c, dtype=np.float64)
    ch_cnt = np.zeros(c, dtype=np.int64)
    met_parts = []

    for start in range(0, len(idx_arr), batch_size):
        b_idx = idx_arr[start : start + batch_size]
        if cache is not None:
            surf_b = cache.surf[b_idx].astype(np.float32)
            mask_b = cache.valid_mask[b_idx] & cache.dc_exclusion_mask[b_idx]
            met_parts.append(cache.met[b_idx])
        else:
            surf_b = np.asarray(surf_arr.get_orthogonal_selection((b_idx, slice(None), slice(None), slice(None))), dtype=np.float32)
            mask_b = np.asarray(valid_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=bool) & np.asarray(
                excl_arr.get_orthogonal_selection((b_idx, slice(None), slice(None))), dtype=bool
            )
            met_parts.append(np.asarray(met_arr.get_orthogonal_selection((b_idx, slice(None))), dtype=np.float32))
        for ch in range(c):
            vals = surf_b[:, ch][mask_b]
            vals = vals[np.isfinite(vals)].astype(np.float64)
            if len(vals) > 0:
                ch_sum[ch] += float(vals.sum())
                ch_sq[ch] += float(np.dot(vals, vals))
                ch_cnt[ch] += int(len(vals))

    surf_mean = np.zeros(c, dtype=np.float32)
    surf_std = np.ones(c, dtype=np.float32)
    for ch in range(c):
        if ch_cnt[ch] > 0:
            mean_v = ch_sum[ch] / ch_cnt[ch]
            var_v = max(0.0, ch_sq[ch] / ch_cnt[ch] - mean_v * mean_v)
            sd_v = float(np.sqrt(var_v))
            surf_mean[ch] = float(mean_v)
            surf_std[ch] = sd_v if sd_v > 1e-6 else 1.0

    met_all = np.concatenate(met_parts, axis=0)
    met_mean = np.nanmean(met_all, axis=0).astype(np.float32)
    met_std = np.nanstd(met_all, axis=0).astype(np.float32)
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
        cache: Grid30Cache | None = None,
    ):
        self.zarr_path = str(zarr_path)
        self.indices = [int(i) for i in indices]
        self.norm = norm_stats
        self.augment = augment
        self.apply_dc_exclusion = apply_dc_exclusion
        self._cache = cache
        if cache is not None:
            self._chip_ids = cache.chip_ids
            self._populations = cache.populations
            self._metros = cache.metros
        else:
            root = zarr.open_group(self.zarr_path, mode="r")
            self._chip_ids = [str(x) for x in root["chip_id"][:]]
            self._populations = [str(x) for x in root["population"][:]]
            self._metros = [str(x) for x in root["metro"][:]]
        self._arrays: dict[str, Any] | None = None

    def _ensure_open(self) -> dict[str, Any]:
        if self._arrays is None:
            root = zarr.open_group(self.zarr_path, mode="r")
            self._arrays = {
                "surf": root["surf"],
                "lst_c": root["lst_c"],
                "valid_mask": root["valid_mask"],
                "dc_exclusion_mask": root["dc_exclusion_mask"],
                "parcel_mask": root["parcel_mask"],
                "met": root["met"],
            }
        return self._arrays

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        idx = self.indices[item]
        if self._cache is not None:
            surf = self._cache.surf[idx].astype(np.float32)
            lst_c = self._cache.lst_c[idx]
            valid = self._cache.valid_mask[idx]
            dc_excl = self._cache.dc_exclusion_mask[idx]
            parcel_mask = self._cache.parcel_mask[idx]
            met = self._cache.met[idx].copy()
        else:
            arrs = self._ensure_open()
            surf = np.asarray(arrs["surf"][idx], dtype=np.float32)
            lst_c = np.asarray(arrs["lst_c"][idx], dtype=np.float32)
            valid = np.asarray(arrs["valid_mask"][idx], dtype=bool)
            dc_excl = np.asarray(arrs["dc_exclusion_mask"][idx], dtype=bool)
            parcel_mask = np.asarray(arrs["parcel_mask"][idx], dtype=np.uint8)
            met = np.asarray(arrs["met"][idx], dtype=np.float32).copy()

        mask = valid & dc_excl if self.apply_dc_exclusion else valid
        mask = mask & np.isfinite(lst_c)

        if self.augment:
            k90 = int(torch.randint(0, 4, (1,)).item())
            hflip = bool(torch.randint(0, 2, (1,)).item())
            vflip = bool(torch.randint(0, 2, (1,)).item())
            surf = apply_dihedral_2d(surf, k90, hflip, vflip)
            lst_c = apply_dihedral_2d(lst_c, k90, hflip, vflip)
            mask = apply_dihedral_2d(mask, k90, hflip, vflip)
            parcel_mask = apply_dihedral_2d(parcel_mask, k90, hflip, vflip)
            u_new, v_new = rotate_wind_uv(met[4], met[5], k90, hflip, vflip)
            met[4], met[5] = u_new, v_new

        raw_t2m = float(met[0]) if np.isfinite(met[0]) else 30.0
        surf_norm = (surf - self.norm.surf_mean[:, None, None]) / self.norm.surf_std[:, None, None]
        surf_norm = np.nan_to_num(surf_norm, nan=0.0, posinf=0.0, neginf=0.0)
        met_norm = np.nan_to_num((met - self.norm.met_mean) / self.norm.met_std, nan=0.0)
        lst_clean = np.nan_to_num(lst_c, nan=0.0)

        return {
            "x": torch.from_numpy(surf_norm),
            "met": torch.from_numpy(met_norm),
            "t2m_c": torch.tensor(raw_t2m, dtype=torch.float32),
            "y": torch.from_numpy(lst_clean[None, ...]),
            "mask": torch.from_numpy(mask[None, ...].astype(np.float32)),
            "parcel_mask": torch.from_numpy(parcel_mask.astype(np.int64)),
            "chip_id": self._chip_ids[idx],
            "population": self._populations[idx],
            "metro": self._metros[idx],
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
        self.zarr_path = str(zarr_path)
        root = zarr.open_group(self.zarr_path, mode="r")
        self.indices = [int(i) for i in indices]
        self.flags = (use_s2, use_s1, use_dw, use_ob, use_alphaearth, use_aux)
        self.augment = augment
        self._chip_ids = [str(x) for x in root["chip_id"][:]]
        self._metros = [str(x) for x in root["metro"][:]]
        self._arrays: dict[str, Any] | None = None

    def _ensure_open(self) -> dict[str, Any]:
        if self._arrays is None:
            root = zarr.open_group(self.zarr_path, mode="r")
            self._arrays = {
                "s2": root["s2"],
                "s1": root["s1"],
                "dynamic_world": root["dynamic_world"],
                "ob_height": root["ob_height"],
                "alphaearth": root["alphaearth"],
                "aux": root["aux"],
                "label": root["label"],
            }
        return self._arrays

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        idx = self.indices[item]
        arrs = self._ensure_open()
        use_s2, use_s1, use_dw, use_ob, use_ae, use_aux = self.flags
        parts = []
        if use_s2:
            parts.append(np.asarray(arrs["s2"][idx], dtype=np.float32))
        if use_s1:
            parts.append(np.asarray(arrs["s1"][idx], dtype=np.float32) / 25.0)
        if use_dw:
            parts.append(np.asarray(arrs["dynamic_world"][idx], dtype=np.float32))
        if use_ob:
            ob = np.asarray(arrs["ob_height"][idx], dtype=np.float32).copy()
            ob[1] = ob[1] / 30.0
            parts.append(ob)
        if use_ae:
            parts.append(np.asarray(arrs["alphaearth"][idx], dtype=np.float32))
        if use_aux:
            aux = np.asarray(arrs["aux"][idx], dtype=np.float32).copy()
            aux[0] = (aux[0] - 30.0) / 10.0
            aux[1] = np.log1p(np.maximum(0.0, aux[1])) / 5.0
            aux[2] = aux[2] / 10.0
            parts.append(aux)

        x = np.nan_to_num(np.concatenate(parts, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(arrs["label"][idx], dtype=np.int64)

        if self.augment:
            k90 = int(torch.randint(0, 4, (1,)).item())
            hflip = bool(torch.randint(0, 2, (1,)).item())
            vflip = bool(torch.randint(0, 2, (1,)).item())
            x = apply_dihedral_2d(x, k90, hflip, vflip)
            y = apply_dihedral_2d(y, k90, hflip, vflip)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "chip_id": self._chip_ids[idx],
            "metro": self._metros[idx],
        }


class TemporalChangeDataset(Dataset):
    """Dataset for Module C annual Siamese construction-timing change detection."""

    def __init__(self, zarr_path: str | Path, indices: Sequence[int]):
        self.zarr_path = str(zarr_path)
        self.indices = [int(i) for i in indices]
        self._arrays: dict[str, Any] | None = None

    def _ensure_open(self) -> dict[str, Any]:
        if self._arrays is None:
            root = zarr.open_group(self.zarr_path, mode="r")
            self._arrays = {
                "x_t0": root["x_t0"],
                "x_t1": root["x_t1"],
                "change_mask": root["change_mask"],
                "height_delta": root["height_delta"],
            }
        return self._arrays

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        idx = self.indices[item]
        arrs = self._ensure_open()
        x_t0 = np.nan_to_num(np.asarray(arrs["x_t0"][idx], dtype=np.float32), nan=0.0)
        x_t1 = np.nan_to_num(np.asarray(arrs["x_t1"][idx], dtype=np.float32), nan=0.0)
        change_mask = np.asarray(arrs["change_mask"][idx], dtype=np.float32)
        height_delta = np.nan_to_num(np.asarray(arrs["height_delta"][idx], dtype=np.float32), nan=0.0)
        return {
            "x0": torch.from_numpy(x_t0),
            "x1": torch.from_numpy(x_t1),
            "change_mask": torch.from_numpy(change_mask[None, ...]),
            "height_delta": torch.from_numpy(height_delta[None, ...]),
        }
