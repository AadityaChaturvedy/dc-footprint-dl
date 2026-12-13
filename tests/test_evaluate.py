import numpy as np
import torch
import zarr

from dcfp.data import NormStats
from dcfp.evaluate import evaluate_thermal
from dcfp.models import CounterfactualUNet


def test_evaluate_thermal_end_to_end(tmp_path):
    zp = tmp_path / "grid30.zarr"
    r = zarr.open_group(str(zp), mode="w")
    r.attrs["scale_m"] = 30.0

    pops = np.array(["dc", "dc", "hard_negative", "hard_negative", "control", "control", "background", "background", "background", "background"])
    metros = np.array(["Mumbai_MMR"] * 5 + ["Chennai"] * 5)
    cids = np.array([f"c_{i}" for i in range(10)])
    n, c, h, w = 10, 16, 32, 32
    rng = np.random.default_rng(7)

    surf = rng.normal(0.0, 1.0, size=(n, c, h, w)).astype(np.float32)
    met = np.zeros((n, 8), dtype=np.float32)
    met[:, 0] = 30.0
    lst = np.full((n, h, w), 35.0, dtype=np.float32)
    lst[0] += 1.5
    lst[1] += 1.2
    valid = np.ones((n, h, w), dtype=bool)
    excl = np.ones((n, h, w), dtype=bool)
    pmask = np.zeros((n, h, w), dtype=np.uint8)
    pmask[0:2, 12:20, 12:20] = 2
    pmask[2:4, 12:20, 12:20] = 1

    r.create_dataset("chip_id", data=cids)
    r.create_dataset("population", data=pops)
    r.create_dataset("metro", data=metros)
    r.create_dataset("surf", data=surf)
    r.create_dataset("lst_c", data=lst)
    r.create_dataset("valid_mask", data=valid)
    r.create_dataset("dc_exclusion_mask", data=excl)
    r.create_dataset("parcel_mask", data=pmask)
    r.create_dataset("met", data=met)

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    m = CounterfactualUNet(in_chans=16, met_dim=8, encoder="scratch", base_ch=8, anchor_t2m=True)
    norm = NormStats(
        surf_mean=np.zeros(16, dtype=np.float32),
        surf_std=np.ones(16, dtype=np.float32),
        met_mean=np.zeros(8, dtype=np.float32),
        met_std=np.ones(8, dtype=np.float32),
    )
    cfg = {
        "cv_mode": "spatial_block",
        "encoder": "scratch",
        "in_chans": 16,
        "met_dim": 8,
        "base_ch": 8,
        "anchor_t2m": True,
    }
    torch.save({"model": m.state_dict(), "norm": norm.to_dict(), "cfg": cfg}, model_dir / "model_fold_0.pt")

    out_dir = tmp_path / "results"
    summary = evaluate_thermal(zp, model_dir, out_dir, inventory_path=tmp_path / "missing.geojson", device="cpu", run_mde=True)

    assert summary["n_calibration_bg"] == 4
    assert len(summary["mde_curve"]) > 0
    for fn in (
        "thermal_summary.json",
        "dc_thermal_sites.csv",
        "placebo_residuals.csv",
        "mde_curve.csv",
        "fig_placebo_residuals.png",
        "fig_mde_curve.png",
    ):
        assert (out_dir / fn).exists(), f"Missing {fn}"
