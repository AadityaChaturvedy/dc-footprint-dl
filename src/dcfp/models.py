"""Deep learning architectures & baselines for Modules A, B, and C."""

from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
    """Feature-wise Linear Modulation (Perez et al., 2018); zero-init ensures identity at zero cond."""

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        groups = min(8, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _FiLMDecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = _ConvBlock(in_ch + skip_ch, out_ch)
        self.film = FiLM(cond_dim, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        h = self.conv(torch.cat([x, skip], dim=1))
        return self.film(h, cond)


class _LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer (Hu et al., 2022)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.lora_b.weight)
        self.scale = float(alpha if alpha is not None else 2 * r) / float(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def _inject_lora(
    module: nn.Module,
    r: int,
    target_names: tuple[str, ...] = ("qkv", "proj", "q_proj", "k_proj", "v_proj"),
) -> int:
    """Freeze `module` and replace matching Linear attention layers with LoRA adapters."""
    for p in module.parameters():
        p.requires_grad_(False)
    if r <= 0:
        return 0
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in target_names:
            setattr(module, name, _LoRALinear(child, r=r))
            count += 1
        elif not isinstance(child, _LoRALinear):
            count += _inject_lora(child, r=r, target_names=target_names)
    return count


def _build_resnet50_backbone(encoder: str, in_chans: int, pretrained: bool) -> nn.Module:
    """Build ResNet-50 multi-scale backbone with optional ImageNet or SSL4EO-S12 weights."""
    import timm

    if encoder == "ssl4eo_resnet50":
        try:
            from torchgeo.models import ResNet50_Weights, resnet50
        except ImportError as exc:
            raise ImportError(
                "ssl4eo_resnet50 requires `torchgeo` (install `pip install -e '.[gfm]'`)."
            ) from exc

    backbone = timm.create_model(
        "resnet50",
        pretrained=(pretrained and encoder == "timm_resnet50"),
        features_only=True,
        in_chans=in_chans,
        out_indices=(0, 1, 2, 3),
    )
    if encoder == "ssl4eo_resnet50" and pretrained:
        ssl_sd = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO).state_dict()
        bb_sd = backbone.state_dict()
        for k, v in bb_sd.items():
            if k != "conv1.weight" and k in ssl_sd and ssl_sd[k].shape == v.shape:
                bb_sd[k] = ssl_sd[k].to(dtype=v.dtype)
        if "conv1.weight" in ssl_sd and "conv1.weight" in bb_sd:
            w13 = ssl_sd["conv1.weight"]
            c13 = w13.shape[1]
            reps = (in_chans + c13 - 1) // c13
            bb_sd["conv1.weight"] = (w13.repeat(1, reps, 1, 1)[:, :in_chans] * (float(c13) / float(in_chans))).to(
                dtype=bb_sd["conv1.weight"].dtype
            )
        backbone.load_state_dict(bb_sd, strict=True)
    return backbone


class CounterfactualUNet(nn.Module):
    """Module A: Met-conditioned heteroscedastic U-Net predicting `(mu, logvar)` of LST (°C)."""

    def __init__(
        self,
        in_chans: int = 16,
        met_dim: int = 8,
        encoder: str = "scratch",
        base_ch: int = 32,
        pretrained: bool = False,
        lora_r: int = 8,
        anchor_t2m: bool = False,
    ):
        super().__init__()
        self.encoder_name = encoder
        self.anchor_t2m = anchor_t2m
        self.cond_mlp = nn.Sequential(
            nn.Linear(met_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        cond_dim = 64

        if encoder == "scratch":
            c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
            self.enc1 = _ConvBlock(in_chans, c1)
            self.enc2 = _ConvBlock(c1, c2)
            self.enc3 = _ConvBlock(c2, c3)
            self.enc4 = _ConvBlock(c3, c4)
            self.pool = nn.MaxPool2d(2)
            self.dec3 = _FiLMDecoderStage(c4, c3, c3, cond_dim)
            self.dec2 = _FiLMDecoderStage(c3, c2, c2, cond_dim)
            self.dec1 = _FiLMDecoderStage(c2, c1, c1, cond_dim)
            out_ch = c1
        elif encoder in ("timm_resnet50", "ssl4eo_resnet50"):
            self.backbone = _build_resnet50_backbone(encoder, in_chans, pretrained)
            f_ch = self.backbone.feature_info.channels()  # [64, 256, 512, 1024]
            self.dec3 = _FiLMDecoderStage(f_ch[3], f_ch[2], 256, cond_dim)
            self.dec2 = _FiLMDecoderStage(256, f_ch[1], 128, cond_dim)
            self.dec1 = _FiLMDecoderStage(128, f_ch[0], 64, cond_dim)
            self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.final_conv = _ConvBlock(64, 32)
            self.final_film = FiLM(cond_dim, 32)
            out_ch = 32
        elif encoder == "prithvi_eo_2_0":
            try:
                import terratorch  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "prithvi_eo_2_0 requires `terratorch` on GPU/Colab (`pip install -e '.[gfm]'`)."
                ) from exc
            self.lora_r = lora_r
            from terratorch.registry import BACKBONE_REGISTRY

            self.backbone = BACKBONE_REGISTRY.build("prithvi_eo_v2_300", pretrained=pretrained)
            _inject_lora(self.backbone, r=lora_r)
            self.proj = nn.Conv2d(1024, 128, kernel_size=1)
            self.skip_enc = _ConvBlock(in_chans, 64)
            self.refine = _ConvBlock(128 + 64, 64)
            self.film = FiLM(cond_dim, 64)
            out_ch = 64
        else:
            raise ValueError(f"Unknown encoder: {encoder}")

        self.head = nn.Conv2d(out_ch, 2, kernel_size=1)
        # Initialize mean LST (or delta above ERA5 T2m) bias near tropical Indian daytime mean
        with torch.no_grad():
            self.head.bias[0] = 5.0 if anchor_t2m else 30.0
            self.head.bias[1] = 0.0

    def forward(
        self,
        x: torch.Tensor,
        met: torch.Tensor,
        t2m_c: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond = self.cond_mlp(met)
        if self.encoder_name == "scratch":
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            d3 = self.dec3(e4, e3, cond)
            d2 = self.dec2(d3, e2, cond)
            h = self.dec1(d2, e1, cond)
        elif self.encoder_name in ("timm_resnet50", "ssl4eo_resnet50"):
            feats = self.backbone(x)
            d3 = self.dec3(feats[3], feats[2], cond)
            d2 = self.dec2(d3, feats[1], cond)
            d1 = self.dec1(d2, feats[0], cond)
            h = self.final_film(self.final_conv(self.final_up(d1)), cond)
            if h.shape[-2:] != x.shape[-2:]:
                h = F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)
        else:
            if x.shape[1] >= 6:
                hls = x[:, :6]
            else:
                pad = x.new_zeros(x.shape[0], 6 - x.shape[1], x.shape[2], x.shape[3])
                hls = torch.cat([x, pad], dim=1)
            feats = self.backbone(hls.unsqueeze(2))  # (B, 6, 1, H, W)
            last = feats[-1]
            if last.ndim == 3:
                # ViT tokens -> 2D grid
                b, n, c = last.shape
                side = int((n - 1) ** 0.5)
                last = last[:, 1 : 1 + side * side, :].transpose(1, 2).reshape(b, c, side, side)
            up = F.interpolate(self.proj(last), size=x.shape[-2:], mode="bilinear", align_corners=False)
            skip = self.skip_enc(x)
            h = self.film(self.refine(torch.cat([up, skip], dim=1)), cond)

        out = self.head(h)
        mu = out[:, :1]
        if self.anchor_t2m and t2m_c is not None:
            mu = mu + t2m_c.to(dtype=out.dtype)[:, None, None, None]
        logvar = out[:, 1:2].clamp(-6.0, 4.0)
        return mu, logvar


def gaussian_nll(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Masked heteroscedastic Gaussian beta-NLL (Seitzer et al., 2022)."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (y - mu) ** 2 / var)
    if beta > 0.0:
        nll = nll * (var.detach() ** beta)
    denom = mask.sum().clamp(min=1.0)
    return (nll * mask).sum() / denom


class AlphaEarthMLP(nn.Module):
    """Per-pixel MLP counterfactual baseline on 64-d AlphaEarth embeddings + meteorology."""

    def __init__(self, in_dim: int = 64, met_dim: int = 8, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim + met_dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 1),
        )

    def forward(self, emb: torch.Tensor, met: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = emb.shape
        met_map = met[:, :, None, None].expand(b, met.shape[1], h, w)
        out = self.net(torch.cat([emb, met_map], dim=1))
        return out[:, :1], out[:, 1:2].clamp(-6.0, 4.0)


class LightGBMCounterfactual:
    """Per-pixel LightGBM counterfactual baseline on identical surface + met features."""

    def __init__(self, n_estimators: int = 300, max_pixels: int = 200_000, seed: int = 42, n_jobs: int | None = None):
        import lightgbm as lgb

        self.max_pixels = max_pixels
        self.seed = seed
        # Single-threaded on macOS to avoid OpenMP/libomp multi-thread segfaults; full cores on Linux/Colab
        jobs = n_jobs if n_jobs is not None else (1 if sys.platform == "darwin" else -1)
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=jobs,
            verbose=-1,
        )

    @staticmethod
    def _flatten_chips(surf: np.ndarray, met: np.ndarray, lst: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, c, h, w = surf.shape
        x_surf = np.transpose(surf, (0, 2, 3, 1)).reshape(-1, c)
        met_rep = np.broadcast_to(met[:, None, None, :], (n, h, w, met.shape[1])).reshape(-1, met.shape[1])
        x_all = np.nan_to_num(np.concatenate([x_surf, met_rep], axis=1), nan=0.0)
        y_all = lst.reshape(-1)
        m_flat = mask.reshape(-1) & np.isfinite(y_all)
        return x_all[m_flat], y_all[m_flat]

    def fit(self, surf: np.ndarray, met: np.ndarray, lst: np.ndarray, mask: np.ndarray) -> "LightGBMCounterfactual":
        x_tr, y_tr = self._flatten_chips(surf, met, lst, mask)
        if len(y_tr) > self.max_pixels:
            rng = np.random.default_rng(self.seed)
            sel = rng.choice(len(y_tr), size=self.max_pixels, replace=False)
            x_tr, y_tr = x_tr[sel], y_tr[sel]
        self.model.fit(x_tr, y_tr)
        return self

    def predict(self, surf: np.ndarray, met: np.ndarray) -> np.ndarray:
        n, c, h, w = surf.shape
        x_surf = np.transpose(surf, (0, 2, 3, 1)).reshape(-1, c)
        met_rep = np.broadcast_to(met[:, None, None, :], (n, h, w, met.shape[1])).reshape(-1, met.shape[1])
        x_all = np.nan_to_num(np.concatenate([x_surf, met_rep], axis=1), nan=0.0)
        preds = self.model.predict(x_all).astype(np.float32)
        return preds.reshape(n, h, w)


class DCDetector(nn.Module):
    """Module B: 3-class segmentation (`0=other, 1=hard_neg, 2=dc`) + chip-level DC score."""

    def __init__(
        self,
        in_chans: int = 26,
        encoder: str = "scratch",
        num_classes: int = 3,
        base_ch: int = 32,
        pretrained: bool = True,
    ):
        super().__init__()
        self.encoder_name = encoder
        if encoder == "scratch":
            c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
            self.enc1 = _ConvBlock(in_chans, c1)
            self.enc2 = _ConvBlock(c1, c2)
            self.enc3 = _ConvBlock(c2, c3)
            self.enc4 = _ConvBlock(c3, c4)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec3 = _ConvBlock(c4 + c3, c3)
            self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec2 = _ConvBlock(c3 + c2, c2)
            self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec1 = _ConvBlock(c2 + c1, c1)
            out_ch = c1
        elif encoder in ("timm_resnet50", "ssl4eo_resnet50"):
            self.backbone = _build_resnet50_backbone(encoder, in_chans, pretrained)
            f_ch = self.backbone.feature_info.channels()
            self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec3 = _ConvBlock(f_ch[3] + f_ch[2], 256)
            self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec2 = _ConvBlock(256 + f_ch[1], 128)
            self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec1 = _ConvBlock(128 + f_ch[0], 64)
            self.up0 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec0 = _ConvBlock(64, 32)
            out_ch = 32
        else:
            raise ValueError(f"Unsupported detector encoder: {encoder}")

        self.seg_head = nn.Conv2d(out_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.encoder_name == "scratch":
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            h = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        else:
            f0, f1, f2, f3 = self.backbone(x)
            d3 = self.dec3(torch.cat([self.up3(f3), f2], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), f1], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), f0], dim=1))
            h = self.dec0(self.up0(d1))
            if h.shape[-2:] != x.shape[-2:]:
                h = F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)

        logits = self.seg_head(h)
        dc_bin_logit = logits[:, 2] - torch.logsumexp(logits[:, :2], dim=1)
        # Top-k spatial pooling (top 0.1% pixels) gives stable site-level DC probability
        k = max(1, (dc_bin_logit.shape[1] * dc_bin_logit.shape[2]) // 1000)
        chip_dc_logit = torch.topk(dc_bin_logit.flatten(1), k=k, dim=1).values.mean(dim=1)
        chip_score = torch.sigmoid(chip_dc_logit)
        return {"logits": logits, "chip_dc_logit": chip_dc_logit, "chip_dc_score": chip_score}


def dice_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: tuple[float, ...] = (0.05, 1.0, 15.0),
    gamma: float = 2.0,
) -> torch.Tensor:
    """Combined multi-class focal CE + foreground-only soft Dice loss for imbalanced DC mapping."""
    w = torch.tensor(class_weights, device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits, target, weight=w, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
    focal = (((1.0 - pt) ** gamma) * ce).mean()

    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    fg_probs = probs[:, 1:]
    fg_onehot = onehot[:, 1:]
    present = fg_onehot.sum(dim=(0, 2, 3)) > 0
    if present.any():
        inter = (fg_probs * fg_onehot).sum(dim=(0, 2, 3))[present]
        union = (fg_probs + fg_onehot).sum(dim=(0, 2, 3))[present]
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (union + 1.0)).mean()
    else:
        dice_loss = logits.new_zeros(())
    return focal + dice_loss


class SiameseChangeNet(nn.Module):
    """Module C: Siamese encoder over `(x_t0, x_t1)` predicting construction mask & height delta."""

    def __init__(self, in_chans: int = 8, base_ch: int = 24):
        super().__init__()
        self.enc1 = _ConvBlock(in_chans, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.enc3 = _ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = _ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = _ConvBlock(base_ch * 2 + base_ch, base_ch)
        self.change_head = nn.Conv2d(base_ch, 1, kernel_size=1)
        self.height_head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.enc1(x)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        return f1, f2, f3

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> dict[str, torch.Tensor]:
        a1, a2, a3 = self._encode(x0)
        b1, b2, b3 = self._encode(x1)
        d3 = b3 - a3
        d2 = self.dec2(torch.cat([self.up2(d3), b2 - a2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), b1 - a1], dim=1))
        return {
            "change_logits": self.change_head(d1),
            "height_delta": self.height_head(d1),
        }
