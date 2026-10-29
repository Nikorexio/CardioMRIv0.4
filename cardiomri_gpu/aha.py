"""Stage 10c: AHA segments of a short-axis slice from the two RV insertion points, and ray-wise scar transmurality.

Pre-registration: JOURNAL.md, "10c — решения по предрегистрации; ПРЕДРЕГИСТРАЦИЯ ОКОНЧАТЕЛЬНАЯ".

Angles are array angles ``atan2(dy, dx)`` (y down) around the centre of the slice frame (``polar.slice_frame``).
The septal arc is the shorter arc between the two points; the "anterior" point is the end of the septal arc reached by
increasing angle (standard radiological view, not mirrored), the other one "inferior".
Basal / mid level: septum split in two (2, 3 / 8, 9), free wall in four (4, 5, 6, 1 / 10, 11, 12, 7, from the inferior
point back to the anterior one); apical: four 90-degree sectors, the septal one (14) centred on the septal arc.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage

from . import polar

N_RAYS = 256
N_SAMPLES = 24
CATEGORY_EDGES = (0.01, 0.25, 0.50, 0.75)      # 0 (< 1 %) / 1-25 / 26-50 / 51-75 / > 75 %
SEGMENTS = {"basal": (1, 2, 3, 4, 5, 6), "mid": (7, 8, 9, 10, 11, 12), "apical": (13, 14, 15, 16)}


def point_angle(point: Sequence[float], centre: Sequence[float]) -> float:
    return math.degrees(math.atan2(point[0] - centre[0], point[1] - centre[1])) % 360.0


def name_points(a1: float, a2: float) -> tuple[float, float]:
    """(anterior, inferior) angles: the septal (shorter) arc runs from the inferior point to the anterior one by
    increasing angle."""
    if (a2 - a1) % 360.0 <= 180.0:          # shorter arc a1 -> a2 increasing
        return a2, a1
    return a1, a2


def ray_segments(anterior: float, inferior: float, level: str, n_rays: int = N_RAYS) -> np.ndarray:
    """AHA segment number of every ray (array angles ``360 k / n_rays``)."""
    theta = 360.0 * np.arange(n_rays) / n_rays
    septal = (anterior - inferior) % 360.0                  # length of the septal arc
    u = (anterior - theta) % 360.0                          # 0 at the anterior point, increasing through the septum
    out = np.zeros(n_rays, dtype=int)
    if level == "apical":
        w = (u - septal / 2.0 + 45.0) % 360.0
        out[:] = np.select([w < 90, w < 180, w < 270], [14, 15, 16], 13)
        return out
    base = 0 if level == "basal" else 6
    sep = u < septal
    frac = np.where(sep, u / max(septal, 1e-6), (u - septal) / max(360.0 - septal, 1e-6))
    out[sep] = np.where(frac[sep] < 0.5, 2, 3) + base
    free = ~sep
    out[free] = np.select([frac[free] < 0.25, frac[free] < 0.5, frac[free] < 0.75], [4, 5, 6], 1) + base
    return out


def ray_transmurality(frame: polar.SliceFrame, scar: np.ndarray, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Fraction of ``n_samples`` evenly spaced wall depths in [0, 1] of every ray that fall in ``scar``."""
    n_rays = len(frame.r_endo)
    angles = 2 * math.pi * np.arange(n_rays) / n_rays
    d = (np.arange(n_samples) + 0.5) / n_samples
    r = frame.r_endo[:, None] + d[None, :] * (frame.r_epi - frame.r_endo)[:, None]
    ys = frame.centre[0] + r * np.sin(angles)[:, None]
    xs = frame.centre[1] + r * np.cos(angles)[:, None]
    hit = ndimage.map_coordinates(scar.astype(np.float32), [ys, xs], order=0, mode="constant", cval=0.0) > 0.5
    return hit.mean(axis=1)


def slice_levels(n: int, basal_first: bool) -> list[str]:
    """Levels of ``n`` ordered slices: floor(n / 3) basal and apical, the rest mid."""
    k = n // 3
    levels = ["basal"] * k + ["mid"] * (n - 2 * k) + ["apical"] * k
    return levels if basal_first else levels[::-1]


def basal_first(cavity_areas: Sequence[float]) -> bool:
    """True when the first third of the stack has the larger mean LV cavity area (the base)."""
    n = len(cavity_areas)
    k = max(1, n // 3)
    a = np.asarray(cavity_areas, dtype=float)
    return bool(a[:k].mean() >= a[-k:].mean())


def category(t: np.ndarray) -> np.ndarray:
    return np.digitize(np.asarray(t, dtype=float), CATEGORY_EDGES, right=False)


def segment_values(frames: Sequence[Optional[polar.SliceFrame]], scar: np.ndarray, levels: dict[int, str],
                   angles: dict[int, tuple[float, float]], rotate_deg: float = 0.0) -> dict[int, float]:
    """Mean ray transmurality per AHA segment over the slices of each level.

    ``frames`` / ``scar`` indexed by slice (scar ``(S, H, W)``); ``levels`` slice -> level; ``angles`` slice -> the two
    insertion-point angles around that slice's frame centre."""
    acc: dict[int, list[np.ndarray]] = {}
    for s, level in levels.items():
        frame = frames[s]
        if frame is None or s not in angles:
            continue
        ant, inf = name_points(*angles[s])
        seg = ray_segments((ant + rotate_deg) % 360.0, (inf + rotate_deg) % 360.0, level, len(frame.r_endo))
        t = ray_transmurality(frame, scar[s])
        for g in np.unique(seg):
            acc.setdefault(int(g), []).append(t[seg == g])
    return {g: float(np.concatenate(v).mean()) for g, v in acc.items()}
