import numpy as np
import torch

from dcfp.data import apply_dihedral_2d, rotate_wind_uv
from dcfp.models import (
    CounterfactualUNet,
    DCDetector,
    FiLM,
    SiameseChangeNet,
    dice_focal_loss,
    gaussian_nll,
)


def test_film_zero_conditioning_is_identity():
    film = FiLM(cond_dim=8, channels=16)
    x = torch.randn(2, 16, 16, 16)
    cond = torch.zeros(2, 8)
    y = film(x, cond)
    assert torch.allclose(x, y)


def test_wind_rotation_consistency():
    # A 100% Eastward wind (u=1, v=0) after 90° CCW matrix rotation (rot90 k=1) points North (u=0, v=1)
    assert rotate_wind_uv(1.0, 0.0, k90=1, hflip=False, vflip=False) == (0.0, 1.0)
    # 4 consecutive 90° rotations restore original vector
    u, v = 2.5, -1.3
    assert rotate_wind_uv(u, v, k90=4, hflip=False, vflip=False) == (u, v)
    # Dihedral helper preserves shape
    arr = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    assert apply_dihedral_2d(arr, k90=4, hflip=False, vflip=False).shape == (1, 4, 4)


def test_counterfactual_unet_fit_reduces_loss():
    torch.manual_seed(0)
    model = CounterfactualUNet(in_chans=16, met_dim=8, encoder="scratch", base_ch=16)
    x = torch.randn(2, 16, 64, 64)
    met = torch.randn(2, 8)
    y = 30.0 + 0.8 * x[:, :1] + 0.5 * met[:, :1, None, None]
    mask = torch.ones_like(y)

    mu, logvar = model(x, met)
    assert mu.shape == (2, 1, 64, 64)
    assert logvar.shape == (2, 1, 64, 64)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        mu, logvar = model(x, met)
        loss = gaussian_nll(mu, logvar, y, mask, beta=0.5)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_detector_and_siamese_shapes():
    det = DCDetector(in_chans=12, encoder="scratch", num_classes=3, base_ch=16)
    x = torch.randn(2, 12, 64, 64)
    out = det(x)
    assert out["logits"].shape == (2, 3, 64, 64)
    assert out["chip_dc_score"].shape == (2,)
    target = torch.randint(0, 3, (2, 64, 64))
    assert float(dice_focal_loss(out["logits"], target).item()) > 0.0

    ch = SiameseChangeNet(in_chans=8, base_ch=16)
    out_c = ch(torch.randn(2, 8, 64, 64), torch.randn(2, 8, 64, 64))
    assert out_c["change_logits"].shape == (2, 1, 64, 64)
    assert out_c["height_delta"].shape == (2, 1, 64, 64)


def test_grid30_ram_cache_matches_disk(tmp_path):
    import zarr

    from dcfp.data import CounterfactualDataset, compute_grid30_norm_stats, load_grid30_cache

    zp = tmp_path / "mini.zarr"
    r = zarr.open_group(str(zp), mode="w")
    r.create_dataset("chip_id", data=np.array(["c0", "c1", "c2"]))
    r.create_dataset("population", data=np.array(["bg", "bg", "bg"]))
    r.create_dataset("metro", data=np.array(["M1", "M1", "M2"]))
    rng = np.random.default_rng(1)
    r.create_dataset("surf", data=rng.uniform(0, 10, (3, 16, 16, 16)).astype(np.float32))
    r.create_dataset("lst_c", data=rng.uniform(25, 40, (3, 16, 16)).astype(np.float32))
    r.create_dataset("valid_mask", data=np.ones((3, 16, 16), dtype=bool))
    r.create_dataset("dc_exclusion_mask", data=np.ones((3, 16, 16), dtype=bool))
    r.create_dataset("parcel_mask", data=np.zeros((3, 16, 16), dtype=np.uint8))
    r.create_dataset("met", data=rng.normal(size=(3, 8)).astype(np.float32))

    cache = load_grid30_cache(zp, batch_size=2)
    n_disk = compute_grid30_norm_stats(zp, [0, 1, 2])
    n_ram = compute_grid30_norm_stats(zp, [0, 1, 2], cache=cache)
    assert np.allclose(n_disk.surf_mean, n_ram.surf_mean, atol=1e-2)

    ds_disk = CounterfactualDataset(zp, [0, 1], n_disk, augment=False)
    ds_ram = CounterfactualDataset(zp, [0, 1], n_ram, augment=False, cache=cache)
    assert torch.allclose(ds_disk[0]["x"], ds_ram[0]["x"], atol=1e-2)
    assert torch.allclose(ds_disk[0]["y"], ds_ram[0]["y"], atol=1e-5)
    assert torch.allclose(ds_disk[0]["met"], ds_ram[0]["met"], atol=1e-5)
