"""Stage 11a: C0 / T2 (+ flag) as extra input channels; the switch off reproduces the single-channel pipeline."""
import pytest
import torch

from cardiomri_gpu import aux_contrast as ax
from cardiomri_gpu.geometry import centred_window
from cardiomri_gpu.models import build_models


@pytest.fixture
def aux_on():
    ax.set_aux_contrast(True)
    yield
    ax.set_aux_contrast(False)


def first_conv(net):
    return next(m for m in net.modules() if isinstance(m, torch.nn.Conv2d))


def test_switch_off_keeps_single_channel():
    nets = build_models((8, 16, 32, 64))
    assert first_conv(nets["myo"]).in_channels == 1 and first_conv(nets["scar"]).in_channels == 3
    roi = torch.rand(2, 1, 16, 16)
    assert ax.attach(roi, None, None, (1.0, 99.0)) is roi


def test_switch_on_channels_and_attach(aux_on):
    nets = build_models((8, 16, 32, 64))
    assert first_conv(nets["myo"]).in_channels == 4 and first_conv(nets["scar"]).in_channels == 6
    window = centred_window(15.5, 15.5, (1.0, 1.0), 32.0, 16)
    roi = torch.rand(3, 1, 16, 16)
    empty = ax.attach(roi, None, window, (1.0, 99.0))
    assert empty.shape == (3, 4, 16, 16) and float(empty[:, 1:].abs().sum()) == 0.0
    aux = torch.rand(3, 2, 32, 32) * 100
    full = ax.attach(roi, aux, window, (1.0, 99.0))
    assert full.shape == (3, 4, 16, 16)
    assert torch.equal(full[:, :1], roi) and bool((full[:, 3] == 1).all())
    assert 0.0 <= float(full[:, 1:3].min()) and float(full[:, 1:3].max()) <= 1.0
    with pytest.raises(ValueError):
        ax.attach(roi, aux[:2], window, (1.0, 99.0))


def test_modality_dropout_only_flagged_and_aux_channels(aux_on):
    x = torch.rand(400, 6, 4, 4)
    x[:200, 3] = 1.0                    # flagged (MyoPS)
    x[200:, 1:4] = 0.0                  # EMIDEC: no series
    g = torch.Generator().manual_seed(0)
    y = ax.modality_dropout(x, g)
    assert torch.equal(y[:, :1], x[:, :1]) and torch.equal(y[:, 4:], x[:, 4:])
    dropped = (y[:200, 3].flatten(1).amax(1) == 0)
    assert 0.35 < float(dropped.float().mean()) < 0.65
    assert float(y[:200][dropped][:, 1:4].abs().sum()) == 0.0
    assert torch.equal(y[:200][~dropped], x[:200][~dropped]) and torch.equal(y[200:], x[200:])


def test_inference_off_and_non_myops(aux_on, tmp_path):
    class R:                            # minimal record
        dataset, image = "EMIDEC", tmp_path / "Case_P001.nii.gz"
    assert ax.series_paths(R) is None and ax.load_aux(R) is None
    ax.set_aux_contrast(True, inference_off=True)

    class M:
        dataset, image = "MyoPS", tmp_path / "myops_training_101_DE.nii.gz"
    assert ax.load_aux(M) is None       # no files on disk, and inference_off
