import math

import numpy as np

from cardiomri_gpu import aha, polar


def ring(size=128, r_in=20, r_out=30, centre=(64.0, 64.0)):
    yy, xx = np.mgrid[0:size, 0:size]
    rr = np.hypot(yy - centre[0], xx - centre[1])
    return (rr >= r_in) & (rr <= r_out), rr, np.degrees(np.arctan2(yy - centre[0], xx - centre[1])) % 360


def test_name_points_shorter_arc():
    assert aha.name_points(100.0, 220.0) == (220.0, 100.0)     # septum 100 -> 220 by increasing angle
    assert aha.name_points(220.0, 100.0) == (220.0, 100.0)
    assert aha.name_points(350.0, 90.0) == (90.0, 350.0)       # arc 350 -> 90 wraps (100 deg)


def test_ray_segments_basal_and_apical():
    ant, inf = 240.0, 120.0                                  # septal arc 120..240 (centred at 180)
    seg = aha.ray_segments(ant, inf, "basal", 360)
    assert seg[230] == 2 and seg[130] == 3                   # anteroseptal near the anterior point
    assert seg[250] == 1 and seg[110] == 4                   # anterior / inferior just outside the septum
    assert set(np.unique(seg)) == {1, 2, 3, 4, 5, 6}
    counts = np.bincount(seg, minlength=7)[1:]
    assert np.all(counts[[1, 2]] == 60) and np.all(counts[[0, 3, 4, 5]] == 60)
    mid = aha.ray_segments(ant, inf, "mid", 360)
    assert np.array_equal(mid, seg + 6)
    apex = aha.ray_segments(ant, inf, "apical", 360)
    assert apex[180] == 14 and apex[90] == 15 and apex[0] == 16 and apex[270] == 13
    assert np.all(np.bincount(apex, minlength=17)[13:] == 90)


def test_ray_transmurality_half_wall():
    myo, rr, ang = ring()
    frame = polar.slice_frame(myo.astype(np.float32))
    scar = myo & (rr <= 25) & (ang < 180)                    # inner half of the wall on half of the rays
    t = aha.ray_transmurality(frame, scar)
    theta = 360 * np.arange(len(t)) / len(t)
    inside = (theta > 10) & (theta < 170)
    outside = (theta > 190) & (theta < 350)
    assert abs(t[inside].mean() - 0.5) < 0.08
    assert t[outside].max() == 0


def test_segment_values_and_levels():
    myo, rr, ang = ring()
    scar = myo & (ang > 125) & (ang < 175)                   # transmural, inside segment 3 (inferoseptal)
    frames = [polar.slice_frame(myo.astype(np.float32))]
    vals = aha.segment_values(frames, scar[None], {0: "basal"}, {0: (120.0, 240.0)})
    assert vals[3] > 0.7 and vals[2] < 0.05 and max(vals[g] for g in (1, 4, 5, 6)) == 0
    rotated = aha.segment_values(frames, scar[None], {0: "basal"}, {0: (120.0, 240.0)}, rotate_deg=60.0)
    assert rotated[3] < vals[3]
    assert aha.slice_levels(7, True) == ["basal"] * 2 + ["mid"] * 3 + ["apical"] * 2
    assert aha.slice_levels(2, True) == ["mid", "mid"]
    assert aha.slice_levels(4, False) == ["apical", "mid", "mid", "basal"]
    assert aha.basal_first([300, 250, 200, 100]) and not aha.basal_first([100, 200, 300])
    assert list(aha.category(np.array([0.0, 0.005, 0.2, 0.3, 0.6, 0.9]))) == [0, 0, 1, 2, 3, 4]


def test_kappa_and_icc_helpers():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from sklearn.metrics import cohen_kappa_score
    from v4_transmurality import icc_a1, kappa_from_confusion
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, 200)
    b = np.clip(a + rng.integers(-1, 2, 200), 0, 4)
    c = np.zeros((5, 5))
    np.add.at(c, (a, b), 1)
    assert math.isclose(kappa_from_confusion(c), cohen_kappa_score(a, b, weights="linear"), rel_tol=1e-9)
    assert math.isclose(kappa_from_confusion(c, linear=False), cohen_kappa_score(a, b), rel_tol=1e-9)
    x = rng.normal(size=50)
    y = x + rng.normal(scale=0.3, size=50) + 0.2
    data = np.stack([x, y], 1)
    n, k = data.shape
    g = data.mean()
    msr = k * ((data.mean(1) - g) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(0) - g) ** 2).sum() / (k - 1)
    mse = (((data - g) ** 2).sum() - msr * (n - 1) - msc * (k - 1)) / ((n - 1) * (k - 1))
    ref = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    assert math.isclose(icc_a1(x, y), ref, rel_tol=1e-9)
