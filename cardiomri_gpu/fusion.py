"""Stage 8: cumulative fusion of Dirichlet evidence over neighbouring points (subjective logic).

Pre-registration: JOURNAL.md, "этап 8 — полярная / дирихле-стадия; ПРЕДРЕГИСТРАЦИЯ".

Binary reduction of the cascade's Dirichlet output at a point i: scar evidence ``A_i = p_i S_i`` and total
``B_i = S_i`` (``S = K / u``).  Cumulative fusion adds the neighbours' evidence:

    p'_i = (A_i + gamma * sum_j K_ij c_j A_j) / (B_i + gamma * sum_j K_ij c_j B_j),

``K`` a Gaussian kernel without its centre, normalised to sum 1 over an interior point (missing neighbours at the
volume ends carry no evidence), ``c`` the neighbour weights (1 for ``uni``).  ``gamma = 0`` returns ``p``.

* ``fuse_grid``  - ROI grid ``(S, H, W)``: in-plane Gaussian ``sigma`` on the own slice and on slices +-1 (weight ``wz``);
* ``fuse_polar`` - polar grid ``(S, A, D)``: Gaussian over the angle (circular) ``sigma_t`` and the depth ``sigma_d``,
  slices +-1 at the same (angle, depth) with weight ``wz``.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

K_CLASSES = 3
U_MIN = 1e-4


def evidence(p: torch.Tensor, u: torch.Tensor, k: int = K_CLASSES) -> tuple[torch.Tensor, torch.Tensor]:
    s = float(k) / u.float().clamp_min(U_MIN)
    return p.float() * s, s


def gaussian(sigma: float, device=None) -> torch.Tensor:
    """Normalised 1D Gaussian, radius ceil(3 sigma); ``sigma = 0`` -> the unit impulse."""
    if sigma <= 0:
        return torch.ones(1, device=device)
    radius = int(math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    return g / g.sum()


def _blur(volume: torch.Tensor, g_rows: torch.Tensor, g_cols: torch.Tensor, circular_rows: bool) -> torch.Tensor:
    """Separable blur of ``(S, R, C)`` along R (optionally circular) and C (zero padding)."""
    x = volume[:, None]
    r, c = g_rows.numel() // 2, g_cols.numel() // 2
    if r:
        x = F.pad(x, (0, 0, r, r), mode="circular") if circular_rows else F.pad(x, (0, 0, r, r))
        x = F.conv2d(x, g_rows.view(1, 1, -1, 1))
    if c:
        x = F.conv2d(F.pad(x, (c, c, 0, 0)), g_cols.view(1, 1, 1, -1))
    return x[:, 0]


def _fuse(a: torch.Tensor, b: torch.Tensor, g_rows: torch.Tensor, g_cols: torch.Tensor, circular_rows: bool,
          wz: float, gamma: float, weights: Optional[torch.Tensor]) -> torch.Tensor:
    p = a / b.clamp_min(1e-12)
    if gamma <= 0:
        return p
    ca, cb = (a, b) if weights is None else (a * weights, b * weights)
    centre = float(g_rows[g_rows.numel() // 2] * g_cols[g_cols.numel() // 2])
    norm = (1.0 - centre) + 2.0 * wz
    if norm <= 0:
        return p
    out = []
    for v, own in ((ca, a), (cb, b)):
        blurred = _blur(v, g_rows, g_cols, circular_rows)
        neigh = blurred - centre * v
        if wz > 0:
            full = blurred
            neigh = neigh + wz * (F.pad(full[:-1], (0, 0, 0, 0, 1, 0)) + F.pad(full[1:], (0, 0, 0, 0, 0, 1)))
        out.append(own + gamma * neigh / norm)
    return out[0] / out[1].clamp_min(1e-12)


def fuse_grid(a: torch.Tensor, b: torch.Tensor, sigma: float, wz: float, gamma: float,
              weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    g = gaussian(sigma, a.device)
    return _fuse(a.float(), b.float(), g, g, False, wz, gamma, weights)


def fuse_polar(a: torch.Tensor, b: torch.Tensor, sigma_t: float, sigma_d: float, wz: float, gamma: float,
               weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``a``, ``b`` on ``(S, A, D)``; slices without a frame must be zero (no evidence)."""
    return _fuse(a.float(), b.float(), gaussian(sigma_t, a.device), gaussian(sigma_d, a.device), True, wz, gamma,
                 weights)
