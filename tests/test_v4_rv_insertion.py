"""Stage 10b: RV insertion points from LV myocardium and RV cavity masks."""
from __future__ import annotations

import math

import numpy as np

from cardiomri_gpu import rv_insertion as rvi


def phantom(a0=120.0, a1=240.0, h=192, w=192, cy=96.0, cx=100.0):
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - cy, xx - cx)
    ang = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
    myo = (r >= 20) & (r <= 30)
    rv = (r > 30.5) & (r <= 50) & (ang >= a0) & (ang <= a1)
    return myo, rv


def test_arc_ends_found():
    myo, rv = phantom()
    ins = rvi.insertion_points(myo, rv, pixel_mm=1.0)
    assert ins is not None
    assert rvi.angular_difference(ins.angles_deg[0], 120) < 4 and rvi.angular_difference(ins.angles_deg[1], 240) < 4
    assert 110 < ins.arc_deg < 130


def test_arc_across_zero_and_no_contact():
    myo, rv = phantom(300, 360)
    rv2 = phantom(0, 40)[1]
    ins = rvi.insertion_points(myo, rv | rv2, pixel_mm=1.0)
    assert rvi.angular_difference(ins.angles_deg[0], 300) < 4 and rvi.angular_difference(ins.angles_deg[1], 40) < 4
    far = np.zeros_like(rv)
    far[0:5, 0:5] = True                                  # RV far from the LV: no contact
    assert rvi.insertion_points(myo, far, pixel_mm=1.0) is None


def test_small_gap_bridged():
    myo, rv = phantom()
    yy, xx = np.mgrid[0:192, 0:192]
    ang = np.degrees(np.arctan2(yy - 96.0, xx - 100.0)) % 360
    rv &= ~((ang > 178) & (ang < 184))                   # 6 deg gap < 10 deg
    ins = rvi.insertion_points(myo, rv, pixel_mm=1.0)
    assert 110 < ins.arc_deg < 130
