"""Networks.

The architectures are state-dict compatible with ``cardiomri/models`` of
v0.3.1.post1 -- same modules, same order, same parameter names -- so a CPU
checkpoint loads here unchanged and a CPU/GPU comparison measures the device,
not a different network.  Added on top:

* ``PDEScarSegNet``  -- ScarSegNet followed by the unrolled anisotropic-diffusion
  layer, i.e. the network *and* the PDE solved jointly;
* ``DirichletUNet``  -- the general single-pass evidential model with mutual
  information as the uncertainty measure;
* a ``spacing`` argument threaded through so the PDE layer works in millimetres.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .aux_contrast import extra_channels
from .pde import AnisotropicDiffusion


class DoubleConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CBAM(nn.Module):
    """Convolutional block attention, identical to the CPU package."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, channels))
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        # amax/mean instead of adaptive_*_pool2d: identical values, but the
        # pooling kernels have no deterministic CUDA backward, which would block
        # strict determinism for no reason.
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        channel_attention = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(batch, channels, 1, 1)
        x = x * channel_attention
        spatial_attention = torch.sigmoid(self.spatial(
            torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)))
        return x * spatial_attention


class UNet2D(nn.Module):
    """Compact U-Net; ``cbam=True`` inserts attention at the bottleneck."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2,
                 channels: Sequence[int] = (32, 64, 128, 256),
                 cbam: bool = False, reduction: int = 16) -> None:
        super().__init__()
        widths = list(channels)
        self.enc = nn.ModuleList()
        previous = in_channels
        for width in widths:
            self.enc.append(DoubleConv2d(previous, width))
            previous = width
        self.pool = nn.MaxPool2d(2)
        self.attn = CBAM(widths[-1], reduction) if cbam else nn.Identity()
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(widths) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2))
            self.dec.append(DoubleConv2d(widths[i - 1] * 2, widths[i - 1]))
        self.head = nn.Conv2d(widths[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = self.pool(x)
        x = self.attn(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([skip, x], dim=1))
        return self.head(x)


class CropNet(nn.Module):
    """Heart-ROI detector: one logit per pixel on the full frame."""

    def __init__(self, channels: Sequence[int] = (32, 64, 128)) -> None:
        super().__init__()
        self.net = UNet2D(1, 1, channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MyoSegNet(nn.Module):
    """Background / myocardium segmenter (U-Net + CBAM)."""

    def __init__(self, channels: Sequence[int] = (32, 64, 128, 256),
                 cbam_reduction: int = 16, in_channels: int = 1) -> None:
        super().__init__()
        self.net = UNet2D(in_channels, 2, channels=channels, cbam=True, reduction=cbam_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def dirichlet_outputs(logits: torch.Tensor, num_classes: int) -> dict[str, torch.Tensor]:
    """alpha = 1 + softplus(z), S = sum alpha, m = alpha/S, u = K/S.

    Forced to fp32: under bf16 autocast ``softplus`` saturates and ``S`` loses the
    precision the evidential uncertainty depends on.
    """
    logits32 = logits.float()
    alpha = 1.0 + F.softplus(logits32)
    concentration = alpha.sum(dim=1, keepdim=True)
    probs = alpha / concentration
    uncertainty = float(num_classes) / concentration
    return {"logits": logits32, "alpha": alpha, "probs": probs,
            "concentration": concentration, "uncertainty": uncertainty}


def mutual_information(alpha: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Epistemic part of the predictive entropy, H[E p] - E H[p]."""
    alpha = alpha.float()
    concentration = alpha.sum(1, keepdim=True)
    mean = alpha / concentration
    entropy = -(mean * torch.log(mean.clamp_min(eps))).sum(1, keepdim=True)
    expected = (mean * (torch.digamma(concentration + 1)
                        - torch.digamma(alpha + 1))).sum(1, keepdim=True)
    return entropy - expected


class ScarSegNet(nn.Module):
    """Scar segmenter with a Dirichlet output head.

    Input ``(B, 3, H, W)``: LGE ROI, myocardium probability, normalised distance
    map.  Classes: 0 outside myocardium, 1 myocardium without scar, 2 scar.
    """

    def __init__(self, channels: Sequence[int] = (32, 64, 128, 256),
                 num_classes: int = 3, cbam_reduction: int = 16, in_channels: int = 3) -> None:
        super().__init__()
        self.net = UNet2D(in_channels, num_classes, channels=channels, cbam=True, reduction=cbam_reduction)
        self.num_classes = int(num_classes)

    def forward(self, x: torch.Tensor, spacing: Sequence[float] = (1.0, 1.0)
                ) -> dict[str, torch.Tensor]:
        del spacing  # accepted for a uniform call signature with PDEScarSegNet
        return dirichlet_outputs(self.net(x), self.num_classes)


class PDEScarSegNet(ScarSegNet):
    """ScarSegNet whose Dirichlet mean is relaxed by the anisotropic-diffusion flow.

    The network produces the initial condition m(0); the layer integrates
    dm/dt = div(w(I) grad m) for a fixed number of explicit steps and returns
    m(T).  ``alpha`` is rescaled to stay consistent with the diffused mean, so the
    evidential quantities (S, u) keep their meaning.
    """

    def __init__(self, channels: Sequence[int] = (32, 64, 128, 256),
                 num_classes: int = 3, cbam_reduction: int = 16,
                 pde_steps: int = 4, pde_eta: float = 5.0, pde_eps: float = 1e-3,
                 learn_pde: bool = True, in_channels: int = 3) -> None:
        super().__init__(channels, num_classes, cbam_reduction, in_channels)
        self.diffusion = AnisotropicDiffusion(steps=pde_steps, eta=pde_eta, eps=pde_eps,
                                              learn_eta=learn_pde, learn_time=learn_pde)

    def forward(self, x: torch.Tensor, spacing: Sequence[float] = (1.0, 1.0)
                ) -> dict[str, torch.Tensor]:
        out = dirichlet_outputs(self.net(x), self.num_classes)
        if self.diffusion.steps > 0:
            image = x[:, :1].float()
            diffused = self.diffusion(out["probs"], image, spacing)
            out["probs_raw"] = out["probs"]
            out["probs"] = diffused
            out["alpha"] = diffused * out["concentration"]
        return out


class DirichletUNet(nn.Module):
    """General single-pass evidential segmenter (cardiomri.models.DirichletUNet2D)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 4,
                 channels: Sequence[int] = (32, 64, 128, 256)) -> None:
        super().__init__()
        self.backbone = UNet2D(in_channels, num_classes, channels=channels)
        self.num_classes = int(num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = dirichlet_outputs(self.backbone(x), self.num_classes)
        out["uncertainty"] = mutual_information(out["alpha"])
        return out


def scar_arch(models_dir) -> dict:
    """Stage 7b: ScarSegNet PDE settings stored next to the weights (``scar_arch.json``); {} when default."""
    import json
    from pathlib import Path
    path = Path(models_dir) / "scar_arch.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_models(channels: Sequence[int] = (32, 64, 128, 256), cbam_reduction: int = 16,
                 num_classes: int = 3, pde_steps: int = 0,
                 crop_channels: Sequence[int] | None = None,
                 learn_pde: bool = True) -> dict[str, nn.Module]:
    """Instantiate the cascade plus the three symmetric control baselines.

    The control set mirrors the CPU A--D experiment: plain 2-D U-Net, attention
    2-D U-Net and a 2.5-D U-Net that sees three adjacent slices.
    """
    channels = tuple(int(c) for c in channels)
    crop = tuple(int(c) for c in (crop_channels or channels[:3]))
    extra = extra_channels()          # stage 11a: C0 / T2 / flag after the LGE channel (0 when the switch is off)
    scar: nn.Module
    if pde_steps > 0:
        scar = PDEScarSegNet(channels=channels, num_classes=num_classes,
                             cbam_reduction=cbam_reduction, pde_steps=pde_steps,
                             learn_pde=learn_pde, in_channels=3 + extra)
    else:
        scar = ScarSegNet(channels=channels, num_classes=num_classes,
                          cbam_reduction=cbam_reduction, in_channels=3 + extra)
    return {
        "crop": CropNet(crop),
        "myo": MyoSegNet(channels=channels, cbam_reduction=cbam_reduction, in_channels=1 + extra),
        "scar": scar,
        "b2": UNet2D(1, num_classes, channels=channels),
        "ba": UNet2D(1, num_classes, channels=channels, cbam=True, reduction=cbam_reduction),
        "b25": UNet2D(3, num_classes, channels=channels),
    }


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
