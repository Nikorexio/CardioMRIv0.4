"""Differentiable architecture search (DARTS) for the ScarSegNet backbone (v0.4, stage 5b).

Search space (pre-registered, JOURNAL 2026-10-17): the U-Net skeleton of ScarSegNet is kept (4 encoder
levels 32/64/128/256, 3 decoder levels, transposed-conv upsampling, skip concatenation, Dirichlet head
and the PDE layer of :class:`PDEScarSegNet`).  Every DoubleConv block becomes

    1x1 projection (in -> out) -> MixedOp -> MixedOp

and each MixedOp chooses among :data:`OPS` (all ``out -> out``, InstanceNorm + LeakyReLU as in v1).
The bottleneck attention chooses between CBAM and identity.  14 MixedOps x 7 ops + 1 binary choice.

* :class:`SearchUNet`  -- continuous relaxation, architecture weights ``alpha`` (softmax per position);
* :func:`derive`       -- the discrete genotype (argmax per position, at most ``MAX_SKIP`` skips);
* :class:`DiscreteUNet` -- the network of one genotype, trained from scratch like ScarSegNet;
* :func:`build_scar`   -- PDEScarSegNet with the v1 backbone or a genotype backbone.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .models import CBAM, PDEScarSegNet

OPS = ("conv3", "conv5", "dil3_2", "dil3_4", "sep3", "sep5", "skip")
MAX_SKIP = 2                     # pre-registered guard against the known DARTS collapse into skips
N_ENC, N_DEC = 4, 3
N_MIXED = 2 * (N_ENC + N_DEC)    # 14


def _norm_act(channels: int) -> list[nn.Module]:
    return [nn.InstanceNorm2d(channels, affine=True), nn.LeakyReLU(0.01, inplace=False)]


def make_op(name: str, channels: int) -> nn.Module:
    if name == "skip":
        return nn.Identity()
    if name in ("conv3", "conv5"):
        k = 3 if name == "conv3" else 5
        return nn.Sequential(nn.Conv2d(channels, channels, k, padding=k // 2, bias=False),
                             *_norm_act(channels))
    if name.startswith("dil3"):
        d = int(name.split("_")[1])
        return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=d, dilation=d, bias=False),
                             *_norm_act(channels))
    if name in ("sep3", "sep5"):
        k = 3 if name == "sep3" else 5
        return nn.Sequential(nn.Conv2d(channels, channels, k, padding=k // 2, groups=channels,
                                       bias=False),
                             nn.Conv2d(channels, channels, 1, bias=False), *_norm_act(channels))
    raise ValueError(name)


def _projection(in_channels: int, out_channels: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), *_norm_act(out_channels))


class MixedOp(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ops = nn.ModuleList(make_op(name, channels) for name in OPS)

    def forward(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return sum(w * op(x) for w, op in zip(weights, self.ops))


class _Skeleton(nn.Module):
    """Shared U-Net wiring; subclasses provide ``block(i, x)`` and ``attention(x)``."""

    def __init__(self, in_channels: int, out_channels: int, channels: Sequence[int]) -> None:
        super().__init__()
        self.widths = list(channels)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(nn.ConvTranspose2d(self.widths[i], self.widths[i - 1], 2, stride=2)
                                for i in range(len(self.widths) - 1, 0, -1))
        self.head = nn.Conv2d(self.widths[0], out_channels, 1)
        # (in, out) of the 7 blocks: encoder then decoder
        ins, previous = [], in_channels
        for width in self.widths:
            ins.append((previous, width))
            previous = width
        for i in range(len(self.widths) - 1, 0, -1):
            ins.append((self.widths[i - 1] * 2, self.widths[i - 1]))
        self.block_shapes = ins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i in range(N_ENC):
            x = self.block(i, x)
            if i < N_ENC - 1:
                skips.append(x)
                x = self.pool(x)
        x = self.attention(x)
        for j, (up, skip) in enumerate(zip(self.up, reversed(skips))):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.block(N_ENC + j, torch.cat([skip, x], dim=1))
        return self.head(x)


class SearchUNet(_Skeleton):
    def __init__(self, in_channels: int = 3, out_channels: int = 3,
                 channels: Sequence[int] = (32, 64, 128, 256), reduction: int = 16) -> None:
        super().__init__(in_channels, out_channels, channels)
        self.proj = nn.ModuleList(_projection(i, o) for i, o in self.block_shapes)
        self.mixed = nn.ModuleList(MixedOp(o) for _, o in self.block_shapes for _ in range(2))
        self.cbam = CBAM(self.widths[-1], reduction)
        # architecture parameters (kept out of the weight optimiser by name)
        self.alpha_ops = nn.Parameter(1e-3 * torch.randn(N_MIXED, len(OPS)))
        self.alpha_att = nn.Parameter(torch.zeros(2))

    def arch_parameters(self) -> list[nn.Parameter]:
        return [self.alpha_ops, self.alpha_att]

    def weight_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if not n.startswith("alpha_")]

    def block(self, i: int, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.alpha_ops.float(), dim=-1)
        x = self.proj[i](x)
        x = self.mixed[2 * i](x, weights[2 * i])
        return self.mixed[2 * i + 1](x, weights[2 * i + 1])

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.alpha_att.float(), dim=-1)
        return w[0] * self.cbam(x) + w[1] * x


class DiscreteUNet(_Skeleton):
    def __init__(self, genotype: dict, in_channels: int = 3, out_channels: int = 3,
                 channels: Sequence[int] = (32, 64, 128, 256), reduction: int = 16) -> None:
        super().__init__(in_channels, out_channels, channels)
        ops = list(genotype["ops"])
        if len(ops) != N_MIXED:
            raise ValueError(f"genotype needs {N_MIXED} ops, got {len(ops)}")
        self.proj = nn.ModuleList(_projection(i, o) for i, o in self.block_shapes)
        self.chosen = nn.ModuleList(make_op(ops[k], o) for k, (_, o) in
                                    enumerate((s for s in self.block_shapes for _ in range(2))))
        self.att = CBAM(self.widths[-1], reduction) if genotype["attention"] == "cbam" else nn.Identity()

    def block(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self.chosen[2 * i + 1](self.chosen[2 * i](self.proj[i](x)))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(x)


def derive(net: SearchUNet) -> dict:
    """Argmax genotype; if more than MAX_SKIP positions pick ``skip``, the positions with the weakest
    skip weight take their best non-skip op instead (pre-registered)."""
    weights = F.softmax(net.alpha_ops.detach().float(), dim=-1).cpu()
    choice = weights.argmax(dim=-1).tolist()
    skip = OPS.index("skip")
    skipped = [k for k, c in enumerate(choice) if c == skip]
    replaced = []
    if len(skipped) > MAX_SKIP:
        order = sorted(skipped, key=lambda k: float(weights[k, skip]))
        for k in order[:len(skipped) - MAX_SKIP]:
            alternatives = weights[k].clone()
            alternatives[skip] = -1.0
            choice[k] = int(alternatives.argmax())
            replaced.append(k)
    att = F.softmax(net.alpha_att.detach().float(), dim=-1).cpu()
    return {"ops": [OPS[c] for c in choice], "attention": "cbam" if att[0] >= att[1] else "none",
            "weights": [[round(float(v), 4) for v in row] for row in weights],
            "attention_weights": [round(float(v), 4) for v in att],
            "skip_replaced": replaced}


def random_genotype(seed: int) -> dict:
    """Uniform random architecture from the same space (control), same skip guard."""
    rng = random.Random(seed)
    ops = [rng.choice(OPS) for _ in range(N_MIXED)]
    skips = [k for k, o in enumerate(ops) if o == "skip"]
    for k in skips[MAX_SKIP:]:
        ops[k] = rng.choice([o for o in OPS if o != "skip"])
    return {"ops": ops, "attention": rng.choice(["cbam", "none"]), "random_seed": seed}


def build_scar(config, genotype: dict | None = None, search: bool = False) -> PDEScarSegNet:
    """PDEScarSegNet with the v1 backbone, a search backbone or a genotype backbone."""
    net = PDEScarSegNet(channels=tuple(config.model.channels), num_classes=config.model.num_classes,
                        cbam_reduction=config.model.cbam_reduction, pde_steps=config.model.pde_steps)
    if search:
        net.net = SearchUNet(3, config.model.num_classes, tuple(config.model.channels),
                             config.model.cbam_reduction)
    elif genotype is not None:
        net.net = DiscreteUNet(genotype, 3, config.model.num_classes, tuple(config.model.channels),
                               config.model.cbam_reduction)
    return net


def load_genotype(models_dir: Path) -> dict | None:
    path = Path(models_dir) / "scar_genotype.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
