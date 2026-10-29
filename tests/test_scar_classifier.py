import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from cardiomri_gpu.metrics import dice
from cardiomri_gpu.scar_classifier import (FirthLogistic, endocardial_distance, patient_dice,
                                           robust_contrast)


def test_firth_solves_its_modified_score_and_stays_finite_under_separation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(float)               # completely separable
    model = FirthLogistic().fit(X, y)
    assert np.all(np.isfinite(model.coef_))
    assert np.max(np.abs(model.modified_score(X, y))) < 1e-6
    p = model.predict_proba(X)[:, 1]
    assert ((p >= 0.5) == (y == 1)).mean() > 0.95


def test_firth_is_close_to_maximum_likelihood_on_a_large_sample():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, 2))
    p = 1 / (1 + np.exp(-(0.3 + X @ np.array([1.0, -0.5]))))
    y = (rng.random(5000) < p).astype(float)
    firth = FirthLogistic().fit(X, y).coef_
    ml = LogisticRegression(C=1e8, max_iter=5000).fit(X, y)
    assert np.allclose(firth[1:], ml.coef_[0], atol=0.02)
    assert abs(firth[0] - ml.intercept_[0]) < 0.02


def test_patient_dice_from_components_equals_mask_dice():
    rng = np.random.default_rng(2)
    rows, patients, reference = [], [], []
    for case in range(4):
        pred = rng.random((20, 20, 3)) > 0.93
        gt = rng.random((20, 20, 3)) > (0.9 if case < 3 else 1.1)     # last one: no GT scar
        labels, count = ndimage.label(pred, structure=np.ones((3, 3, 3)))
        keep_mask = np.zeros_like(pred)
        for index in range(1, count + 1):
            component = labels == index
            kept = index % 2 == 0
            rows.append({"case_id": f"c{case}", "size_voxels": int(component.sum()),
                         "overlap_voxels": int((component & gt).sum()), "kept": kept})
            keep_mask |= component & kept
        patients.append({"case_id": f"c{case}", "gt_voxels": int(gt.sum())})
        reference.append(dice(torch.from_numpy(keep_mask), torch.from_numpy(gt)))
    comps = pd.DataFrame(rows)
    ours = patient_dice(comps, pd.DataFrame(patients), comps.kept.to_numpy())
    assert np.allclose(ours, reference)


def test_endocardial_distance_and_contrast():
    y, x = np.mgrid[:40, :40]
    radius = np.hypot(y - 20, x - 20)
    ring = ((radius >= 8) & (radius <= 12))[..., None]
    distance = endocardial_distance(ring, (1.0, 1.0))
    assert distance[20, 28, 0] <= 1.5            # inner edge of the ring (radius 8)
    assert distance[20, 32, 0] >= 4.5            # outer edge (radius 12)
    open_ring = ring.copy()
    open_ring[18:23, 28:34, 0] = False           # broken ring -> no cavity
    assert np.isinf(endocardial_distance(open_ring, (1.0, 1.0))).all()
    image = np.random.default_rng(3).normal(100, 10, ring.shape)
    bright = ring & (x[..., None] > 30)
    image[bright] += 60
    assert robust_contrast(image, bright, ring & ~bright) > 4


def test_crc_threshold_bounds_the_calibration_risk():
    from cardiomri_gpu.scar_classifier import crc_threshold
    # 9 normals (max scores 0.1 .. 0.9) and one pathological; alpha 0.2 -> at most 1 of 9
    rows, patients = [], []
    for i in range(9):
        rows.append({"case_id": f"n{i}", "score": 0.1 * (i + 1)})
        patients.append({"case_id": f"n{i}", "has_true_scar": False})
    patients.append({"case_id": "empty", "has_true_scar": False})   # normal, no component
    rows.append({"case_id": "p0", "score": 0.95})
    patients.append({"case_id": "p0", "has_true_scar": True})
    comps, patients = pd.DataFrame(rows), pd.DataFrame(patients)
    lam = crc_threshold(comps, patients, comps.score.to_numpy(), 0.2)
    n = 10
    risk = sum(0.1 * (i + 1) >= lam for i in range(9)) / n
    assert n / (n + 1) * risk + 1 / (n + 1) <= 0.2
    assert abs(lam - 0.9) < 1e-9                   # the loosest threshold that satisfies it
    assert crc_threshold(comps, patients, comps.score.to_numpy(), 0.05) == float("inf")


def test_crc_keeps_everything_when_no_calibration_normal_has_a_component():
    from cardiomri_gpu.scar_classifier import crc_threshold
    comps = pd.DataFrame({"case_id": ["p0", "p1"], "score": [0.3, 0.9]})
    patients = pd.DataFrame({"case_id": [f"n{i}" for i in range(20)] + ["p0", "p1"],
                             "has_true_scar": [False] * 20 + [True, True]})
    assert crc_threshold(comps, patients, comps.score.to_numpy(), 0.1) == float("-inf")
