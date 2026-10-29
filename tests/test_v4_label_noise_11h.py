"""Stage 11h: controlled per-patient scar-contour offset."""
import torch

from cardiomri_gpu import label_noise as ln


def labels():
    y = torch.zeros(2, 30, 30, dtype=torch.long)
    y[:, 5:25, 5:25] = 1
    y[0, 10:20, 10:20] = 2
    return y


def test_off_is_identity_and_deterministic():
    ln.set_label_shift(0.0)
    y = labels()
    assert ln.shift_classes(y, (1.0, 1.0), "Case_P001") is y
    ln.set_label_shift(1.0, 7)
    assert ln.patient_delta("Case_P001") == ln.patient_delta("Case_P001") != ln.patient_delta("Case_P002")
    ln.set_label_shift(0.0)


def test_shift_grows_and_shrinks_inside_myocardium(monkeypatch):
    y = labels()
    for delta, expect in ((1.0, 12 * 12), (-1.0, 8 * 8), (2.0, 14 * 14)):
        monkeypatch.setattr(ln, "patient_delta", lambda case_id, d=delta: d)
        out = ln.shift_classes(y, (1.0, 1.0), "x")
        assert int((out[0] == 2).sum()) == expect if abs(delta) != 2.0 else int((out[0] == 2).sum()) >= 12 * 12
        assert torch.equal(out >= 1, y >= 1) and torch.equal(out[1], y[1])
    monkeypatch.setattr(ln, "patient_delta", lambda case_id: 100.0)
    out = ln.shift_classes(y, (1.0, 1.0), "x")
    assert torch.equal((out[0] == 2), (y[0] >= 1))                      # growth stops at the myocardium


def test_grey_relabel_changes_only_grey_zone():
    import numpy as np
    rng = np.random.default_rng(0)
    y = np.zeros((2, 40, 40), dtype=np.int64)
    y[:, 5:35, 5:35] = 1
    y[:, 15:25, 15:20] = 2
    img = rng.normal(100.0, 5.0, y.shape)                               # remote myocardium ~ N(100, 5)
    img[:, 15:25, 15:20] = 200.0                                        # bright core
    img[:, 15:25, 20:24] = 115.0                                        # grey band next to the scar (z = 3)
    img[:, 15:25, 13:15] = 115.0
    y[:, 15:25, 13:15] = 2                                              # expert includes half of the grey band
    ln.set_label_grey(0.16, 3)
    out = ln.grey_relabel(y, img, (1.0, 1.0), "MyoPS_101")
    changed = out != y
    grey = (img == 115.0)
    assert not (changed & ~grey).any()                                  # nothing outside the grey zone moves
    assert np.array_equal(out >= 1, y >= 1)
    assert np.array_equal(out, ln.grey_relabel(y, img, (1.0, 1.0), "MyoPS_101"))   # deterministic
    ln.set_label_grey(0.0)
    assert ln.shift_classes(torch.from_numpy(y), (1.0, 1.0), "MyoPS_101", torch.from_numpy(img)).equal(torch.from_numpy(y))
