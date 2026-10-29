"""Stage 10b: right-ventricular insertion points of one short-axis slice from LV myocardium and RV cavity masks.

Pre-registration: JOURNAL.md, "этап 10b — точки прикрепления ПЖ; ПРЕДРЕГИСТРАЦИЯ".

Rule (the same for reference labels and for predictions): rays from the LV centre (``polar.slice_frame`` of the LV
myocardium mask); an angle is in *contact* with the RV when the RV cavity occurs within ``CONTACT_MM`` outside the
epicardial radius of that ray.  The contact arc is the largest circular run of contact angles after bridging gaps of
up to ``GAP_DEG``; arcs shorter than ``MIN_ARC_DEG`` mean "no RV contact on this slice".  The insertion points are the
two ends of the arc, reported as angles (deg; the ``polar`` convention: 0 = +x, growing towards +y, i.e. clockwise on
screen) and as (y, x) positions on the epicardium.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage

from . import polar

CONTACT_MM = 3.0
GAP_DEG = 10.0
MIN_ARC_DEG = 20.0
N_ANGLES = 360


@dataclass
class Insertion:
    angles_deg: tuple[float, float]        # arc ends, the arc runs from the first to the second (increasing angle)
    points_yx: tuple[tuple[float, float], tuple[float, float]]
    arc_deg: float
    centre: tuple[float, float]


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Circular runs of True as (start, length)."""
    n = len(flags)
    if flags.all():
        return [(0, n)]
    if not flags.any():
        return []
    start = int(np.flatnonzero(~flags)[0]) + 1          # begin right after a False
    rolled = np.roll(flags, -start)
    runs, i = [], 0
    while i < n:
        if rolled[i]:
            j = i
            while j < n and rolled[j]:
                j += 1
            runs.append(((i + start) % n, j - i))
            i = j
        else:
            i += 1
    return runs


def insertion_points(myo: np.ndarray, rv: np.ndarray, pixel_mm: float,
                     n_angles: int = N_ANGLES, contact_mm: float = CONTACT_MM) -> Optional[Insertion]:
    """Insertion points of one slice; ``myo`` / ``rv`` boolean (H, W); ``None`` without LV frame or RV contact."""
    frame = polar.slice_frame(myo.astype(np.float32), n_angles=n_angles, n_depth=4)
    if frame is None or not rv.any():
        return None
    cy, cx = frame.centre
    angles = 2 * math.pi * np.arange(n_angles) / n_angles
    steps = np.arange(0.0, contact_mm / pixel_mm + 1e-9, 0.5)
    r = frame.r_epi[:, None] + steps[None, :]
    ys = cy + r * np.sin(angles)[:, None]
    xs = cx + r * np.cos(angles)[:, None]
    hit = ndimage.map_coordinates(rv.astype(np.float32), [ys, xs], order=0, mode="constant", cval=0.0) > 0.5
    contact = hit.any(axis=1)
    gap = int(round(GAP_DEG / 360.0 * n_angles))
    if gap:                                              # close small gaps circularly
        closed = contact.copy()
        for start, length in _runs(~contact):
            if length <= gap:
                closed[(start + np.arange(length)) % n_angles] = True
        contact = closed
    runs = _runs(contact)
    if not runs:
        return None
    start, length = max(runs, key=lambda s: s[1])
    arc = length * 360.0 / n_angles
    if arc < MIN_ARC_DEG or length == n_angles:
        return None
    ends = (start, (start + length - 1) % n_angles)
    pts = tuple((float(cy + frame.r_epi[k] * math.sin(angles[k])), float(cx + frame.r_epi[k] * math.cos(angles[k])))
                for k in ends)
    return Insertion((ends[0] * 360.0 / n_angles, ends[1] * 360.0 / n_angles), pts, arc, (cy, cx))


def angular_difference(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def matched_errors(pred: Insertion, ref: Insertion) -> tuple[float, float]:
    """Angular errors of the two points; the arc direction is kept (first end to first end), as both come from the
    same convention -- swapping would hide a mirrored prediction."""
    return (angular_difference(pred.angles_deg[0], ref.angles_deg[0]),
            angular_difference(pred.angles_deg[1], ref.angles_deg[1]))
