"""Stage 5g: 3D refinement of the scar map produced by the 2D cascade.

``ScarRefine3D`` sees every slice of a patient at once: input ``(B, 4, S, H, W)`` with the channels
``[LGE ROI, p_myo, p_scar, u]`` of the 2D cascade on the ROI grid.  The slices are thick (EMIDEC ~10 mm,
MyoPS ~17 mm) and few (2-10), so the network is anisotropic: every block is an in-plane 1x3x3 convolution
followed by a 3x1x1 one that mixes neighbouring slices, and pooling is in-plane only.

The output is a correction of the 2D scar logit, ``logit(p_scar) + delta``; the layer producing ``delta`` starts
at zero, so an untrained network returns the 2D solution.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

P_EPS = 1e-4


class Block3D(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, (1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(cout, cout, (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScarRefine3D(nn.Module):
    """Anisotropic 3D U-Net returning the refined scar logit ``(B, 1, S, H, W)``."""

    def __init__(self, in_channels: int = 4, channels: Sequence[int] = (16, 32, 64, 128),
                 scar_channel: int = 2) -> None:
        super().__init__()
        self.scar_channel = int(scar_channel)
        self.down = nn.ModuleList()
        cin = in_channels
        for c in channels:
            self.down.append(Block3D(cin, c))
            cin = c
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.up.append(nn.ConvTranspose3d(cin, c, (1, 2, 2), stride=(1, 2, 2)))
            self.merge.append(Block3D(2 * c, c))
            cin = c
        self.delta = nn.Conv3d(cin, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = x[:, self.scar_channel:self.scar_channel + 1].float().clamp(P_EPS, 1 - P_EPS)
        base = torch.log(p) - torch.log1p(-p)
        skips = []
        h = x
        for i, block in enumerate(self.down):
            h = block(h)
            if i < len(self.down) - 1:
                skips.append(h)
                h = F.max_pool3d(h, (1, 2, 2))
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            h = merge(torch.cat([up(h), skip], dim=1))
        return base + self.delta(h).float()


def refine_loss(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE over every voxel + soft Dice when the volume has scar (one volume per batch item)."""
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(logit, target)
    prob = torch.sigmoid(logit)
    dims = tuple(range(1, prob.ndim))
    has = target.flatten(1).amax(dim=1) > 0
    if not bool(has.any()):
        return bce
    inter = (prob * target).sum(dims)
    dice = 1 - (2 * inter + 1e-6) / (prob.sum(dims) + target.sum(dims) + 1e-6)
    return bce + dice[has].mean()


def augment_volume(x: torch.Tensor, y: torch.Tensor, generator: torch.Generator,
                   gamma: tuple[float, float] = (0.7, 1.5), scale: tuple[float, float] = (0.9, 1.1),
                   intensity: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Flips (H, W, z), 90-degree rotation -- the same for every channel and slice; gamma / scale on LGE only.

    ``x`` is ``(C, S, H, W)``, ``y`` is ``(S, H, W)``.  ``intensity=False`` (stage 5g-v2: probability channels
    only) skips the photometric part.
    """
    draw = torch.rand(6, generator=generator)
    if draw[0] < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if draw[1] < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    if draw[2] < 0.5:
        x, y = x.flip(-3), y.flip(-3)
    k = int(draw[3] * 4) % 4
    if k:
        x, y = torch.rot90(x, k, dims=(-2, -1)), torch.rot90(y, k, dims=(-2, -1))
    if not intensity:
        return x, y
    g = gamma[0] + float(draw[4]) * (gamma[1] - gamma[0])
    s = scale[0] + float(draw[5]) * (scale[1] - scale[0])
    lge = (x[:1].clamp(0, 1) ** g * s).clamp(0, 1)
    return torch.cat([lge, x[1:]], dim=0), y
