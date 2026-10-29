"""Stage 8: unwrapping of the left-ventricular myocardium into "angle x wall depth" per slice.

Pre-registration: JOURNAL.md, "этап 8 — полярная / дирихле-стадия; ПРЕДРЕГИСТРАЦИЯ".

For every short-axis slice the predicted myocardium (``p_myo >= 0.5``, largest component) defines a frame:
the LV centre (centroid of the cavity enclosed by the myocardium, else of the myocardium itself) and, along
``n_angles`` rays, the endocardial and epicardial radii (first continuous myocardium run of the ray, gaps up to
2 px bridged; circular median over 5 rays; rays without myocardium interpolated circularly).  Depth is the
normalised distance ``d = (r - r_endo) / (r_epi - r_endo)`` sampled at ``n_depth`` bin centres on
``[DEPTH_LO, DEPTH_HI]``; the margin outside ``[0, 1]`` keeps scar next to the predicted wall inside the band.

``to_polar`` samples a ``(S, H, W)`` map onto ``(S, A, D)`` (bilinear); ``from_polar`` writes a polar map back to
the ROI pixels of the band and leaves every other pixel (and slices without a frame) unchanged.
``isotonic_decreasing`` is the weighted least-squares non-increasing fit of every profile (min-max formula).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

N_ANGLES = 256
N_DEPTH = 24
DEPTH_LO, DEPTH_HI = -0.25, 1.25
MIN_MYO_PIXELS = 20
MIN_CAVITY_PIXELS = 10
RAY_STEP = 0.5          # px
RAY_GAP = 2.0           # px bridged inside one myocardium run
MEDIAN_RAYS = 5


def depth_centres(n_depth: int = N_DEPTH) -> np.ndarray:
    step = (DEPTH_HI - DEPTH_LO) / n_depth
    return DEPTH_LO + (np.arange(n_depth) + 0.5) * step


@dataclass
class SliceFrame:
    centre: tuple[float, float]          # (y, x) on the ROI grid, px
    r_endo: np.ndarray                   # (A,)
    r_epi: np.ndarray                    # (A,)
    valid_rays: float                    # fraction of rays that met the myocardium
    forward: torch.Tensor                # (A, D, 2) grid_sample coordinates (x, y), normalised
    band: torch.Tensor                   # (H, W) bool, pixels whose depth lies in [DEPTH_LO, DEPTH_HI]
    inverse: torch.Tensor                # (n_band, 2) grid_sample coordinates into the wrapped polar map


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (1 + int(np.argmax(sizes)))


def _circular_fill(values: np.ndarray, ok: np.ndarray) -> np.ndarray:
    if ok.all():
        return values
    a = len(values)
    idx = np.arange(a)
    good = idx[ok]
    ext_x = np.concatenate([good - a, good, good + a])
    ext_y = np.concatenate([values[ok]] * 3)
    return np.interp(idx, ext_x, ext_y)


def slice_frame(p_myo: np.ndarray, n_angles: int = N_ANGLES, n_depth: int = N_DEPTH) -> Optional[SliceFrame]:
    """Frame of one slice from its myocardium probability ``(H, W)``; ``None`` when there is no myocardium."""
    mask = _largest_component(np.asarray(p_myo) >= 0.5)
    if mask.sum() < MIN_MYO_PIXELS:
        return None
    h, w = mask.shape
    cavity = ndimage.binary_fill_holes(mask) & ~mask
    region = cavity if cavity.sum() >= MIN_CAVITY_PIXELS else mask
    cy, cx = (float(v) for v in ndimage.center_of_mass(region))

    angles = 2 * math.pi * np.arange(n_angles) / n_angles
    radii = np.arange(0.0, math.hypot(h, w), RAY_STEP)
    ys = cy + radii[None, :] * np.sin(angles)[:, None]
    xs = cx + radii[None, :] * np.cos(angles)[:, None]
    hit = ndimage.map_coordinates(mask.astype(np.float32), [ys, xs], order=1, mode="constant", cval=0.0) >= 0.5
    gap = int(round(RAY_GAP / RAY_STEP))
    r_endo = np.zeros(n_angles)
    r_epi = np.zeros(n_angles)
    ok = hit.any(axis=1)
    for k in np.flatnonzero(ok):
        inside = np.flatnonzero(hit[k])
        first = inside[0]
        breaks = np.flatnonzero(np.diff(inside) > gap + 1)
        last = inside[breaks[0]] if len(breaks) else inside[-1]
        r_endo[k] = max(0.0, radii[first] - RAY_STEP / 2)
        r_epi[k] = radii[last] + RAY_STEP / 2
    r_endo = _circular_fill(r_endo, ok)
    r_epi = _circular_fill(r_epi, ok)
    r_endo = ndimage.median_filter(r_endo, size=MEDIAN_RAYS, mode="wrap")
    r_epi = ndimage.median_filter(r_epi, size=MEDIAN_RAYS, mode="wrap")
    r_epi = np.maximum(r_epi, r_endo + 1.0)

    # forward grid: (A, D) -> source (y, x)
    d = depth_centres(n_depth)
    r = np.clip(r_endo[:, None] + d[None, :] * (r_epi - r_endo)[:, None], 0.0, None)
    fy = cy + r * np.sin(angles)[:, None]
    fx = cx + r * np.cos(angles)[:, None]
    forward = torch.from_numpy(np.stack([2 * fx / (w - 1) - 1, 2 * fy / (h - 1) - 1], axis=-1)).float()

    # inverse: every ROI pixel -> (angle index, depth index)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy, dx = gy - cy, gx - cx
    rr = np.hypot(dy, dx)
    kk = (np.arctan2(dy, dx) % (2 * math.pi)) / (2 * math.pi) * n_angles      # [0, A)
    k0 = np.floor(kk).astype(int) % n_angles
    k1 = (k0 + 1) % n_angles
    fk = kk - np.floor(kk)
    re = (1 - fk) * r_endo[k0] + fk * r_endo[k1]
    rp = (1 - fk) * r_epi[k0] + fk * r_epi[k1]
    depth = (rr - re) / (rp - re)
    band = (depth >= DEPTH_LO) & (depth <= DEPTH_HI)
    jj = (depth - DEPTH_LO) / (DEPTH_HI - DEPTH_LO) * n_depth - 0.5
    jj = np.clip(jj, 0.0, n_depth - 1.0)
    # wrapped polar map has A + 1 rows (row A = row 0); grid x = depth, y = angle
    inv = np.stack([2 * jj[band] / max(1, n_depth - 1) - 1, 2 * kk[band] / n_angles - 1], axis=-1)
    return SliceFrame((cy, cx), r_endo, r_epi, float(ok.mean()), forward, torch.from_numpy(band),
                      torch.from_numpy(inv).float())


def volume_frames(p_myo: torch.Tensor | np.ndarray, n_angles: int = N_ANGLES,
                  n_depth: int = N_DEPTH) -> list[Optional[SliceFrame]]:
    p = p_myo.float().cpu().numpy() if isinstance(p_myo, torch.Tensor) else np.asarray(p_myo, dtype=np.float32)
    return [slice_frame(p[s], n_angles, n_depth) for s in range(p.shape[0])]


def to_polar(volume: torch.Tensor, frames: Sequence[Optional[SliceFrame]],
             n_angles: int = N_ANGLES, n_depth: int = N_DEPTH) -> torch.Tensor:
    """``(S, H, W)`` -> ``(S, A, D)``; slices without a frame are zeros (see ``polar_valid``)."""
    out = torch.zeros(volume.shape[0], n_angles, n_depth, dtype=torch.float32, device=volume.device)
    for s, frame in enumerate(frames):
        if frame is None:
            continue
        img = volume[s].float()[None, None]
        grid = frame.forward.to(volume.device)[None]
        out[s] = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
    return out


def polar_valid(frames: Sequence[Optional[SliceFrame]]) -> torch.Tensor:
    return torch.tensor([f is not None for f in frames], dtype=torch.bool)


def from_polar(polar: torch.Tensor, frames: Sequence[Optional[SliceFrame]], base: torch.Tensor) -> torch.Tensor:
    """Write ``(S, A, D)`` back onto the band pixels of ``base`` ``(S, H, W)``; other pixels are copied."""
    out = base.float().clone()
    for s, frame in enumerate(frames):
        if frame is None or not bool(frame.band.any()):
            continue
        wrapped = torch.cat([polar[s], polar[s][:1]], dim=0).float()[None, None]   # (1, 1, A + 1, D)
        grid = frame.inverse.to(polar.device)[None, :, None, :]                    # (1, n, 1, 2)
        values = F.grid_sample(wrapped, grid, mode="bilinear", padding_mode="border", align_corners=True)
        band = frame.band.to(out.device)
        out[s][band] = values[0, 0, :, 0].to(out.dtype)
    return out


def band_volume(frames: Sequence[Optional[SliceFrame]], shape: Sequence[int]) -> torch.Tensor:
    s, h, w = shape
    band = torch.zeros(s, h, w, dtype=torch.bool)
    for i, frame in enumerate(frames):
        if frame is not None:
            band[i] = frame.band
    return band


class PolarStack:
    """Batched forward / inverse mapping of one patient (all slices at once) on one device."""

    def __init__(self, frames: Sequence[Optional[SliceFrame]], shape: Sequence[int], device,
                 n_angles: int = N_ANGLES, n_depth: int = N_DEPTH) -> None:
        s, h, w = (int(v) for v in shape)
        self.shape, self.n_angles, self.n_depth = (s, h, w), n_angles, n_depth
        self.valid = polar_valid(frames).to(device)
        forward = torch.zeros(s, n_angles, n_depth, 2)
        n_max = max([int(f.band.sum()) for f in frames if f is not None] + [1])
        inverse = torch.zeros(s, n_max, 1, 2)
        self.flat_index = torch.zeros(s, n_max, dtype=torch.long)
        self.count = torch.zeros(s, dtype=torch.long)
        for i, f in enumerate(frames):
            if f is None:
                continue
            forward[i] = f.forward
            idx = torch.nonzero(f.band.flatten(), as_tuple=False)[:, 0]
            inverse[i, :idx.numel(), 0] = f.inverse
            self.flat_index[i, :idx.numel()] = idx
            self.count[i] = idx.numel()
        self.forward = forward.to(device)
        self.inverse = inverse.to(device)
        self.flat_index = self.flat_index.to(device)
        self.mask = (torch.arange(n_max, device=device)[None, :] < self.count.to(device)[:, None])
        self.band = band_volume(frames, (s, h, w)).to(device)

    def to_polar(self, volume: torch.Tensor) -> torch.Tensor:
        """``(S, H, W)`` -> ``(S, A, D)``; slices without a frame are zero."""
        out = F.grid_sample(volume.float()[:, None], self.forward, mode="bilinear", padding_mode="border",
                            align_corners=True)[:, 0]
        return out * self.valid[:, None, None]

    def add_from_polar(self, base: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """``base`` + the polar ``delta`` mapped back onto the band pixels (others unchanged)."""
        wrapped = torch.cat([delta, delta[:, :1]], dim=1).float()[:, None]          # (S, 1, A + 1, D)
        values = F.grid_sample(wrapped, self.inverse, mode="bilinear", padding_mode="border",
                               align_corners=True)[:, 0, :, 0]                       # (S, n_max)
        values = values * self.mask
        out = base.float().clone().reshape(base.shape[0], -1)
        out.scatter_add_(1, self.flat_index, values)
        return out.reshape(base.shape)


def isotonic_decreasing(values: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Weighted least-squares non-increasing fit along the last axis (``x_i = min_{j<=i} max_{k>=i} mean_w(j..k)``)."""
    x = values.float()
    w = torch.ones_like(x) if weights is None else weights.float().clamp_min(1e-6)
    n = x.shape[-1]
    zero = torch.zeros(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
    cw = torch.cat([zero, torch.cumsum(w, -1)], -1)
    cwx = torch.cat([zero, torch.cumsum(w * x, -1)], -1)
    j = torch.arange(n, device=x.device)
    # mean[j, k] over j..k (k >= j), shape (..., n, n)
    mean = (cwx[..., None, 1:] - cwx[..., :-1, None]) / (cw[..., None, 1:] - cw[..., :-1, None]).clamp_min(1e-12)
    valid = j[None, :] >= j[:, None]                                  # [j, k]: k >= j
    mean = torch.where(valid, mean, torch.full_like(mean, -math.inf))
    # suffix max over k >= i for every j: flip, cummax, flip
    suffix = torch.flip(torch.cummax(torch.flip(mean, [-1]), -1).values, [-1])     # [j, i] = max_{k>=i} mean[j, k]
    suffix = torch.where(valid, suffix, torch.full_like(suffix, math.inf))          # need j <= i
    return torch.min(suffix, dim=-2).values                                         # min over j


def monotone_profile(polar: torch.Tensor, weights: Optional[torch.Tensor] = None,
                     n_depth: int = N_DEPTH) -> torch.Tensor:
    """Non-increasing fit from the endocardium outwards on the depth bins with ``d >= 0``; inner margin unchanged."""
    start = int(np.flatnonzero(depth_centres(n_depth) >= 0.0)[0])
    out = polar.float().clone()
    w = None if weights is None else weights[..., start:]
    out[..., start:] = isotonic_decreasing(polar[..., start:], w)
    return out
