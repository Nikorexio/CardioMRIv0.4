"""v0.4 preprocessing: pad modes, heart mask rule, pre-crop simulation."""
import torch

from cardiomri_gpu import datasets
from cardiomri_gpu.datasets import (heart_mask, percentile_scale, set_pad_mode, window_scale)
from cardiomri_gpu.geometry import centred_window, resample
from cardiomri_gpu.precrop import PreCrop


def _window_past_edge():
    torch.manual_seed(0)
    image = torch.randn(3, 40, 40) * 100 - 20          # signed, like PSIR
    window = centred_window(5.0, 5.0, (1.0, 1.0), 60.0, 64)   # extends past the image
    return image, window


def test_zeros_mode_is_v032_path():
    image, window = _window_past_edge()
    set_pad_mode("zeros")
    assert torch.equal(window_scale(image, window), percentile_scale(resample(image, window)))


def test_masked_mode_zero_outside_and_scaled_inside():
    image, window = _window_past_edge()
    try:
        set_pad_mode("masked")
        out = window_scale(image, window)
    finally:
        set_pad_mode("zeros")
    inside = resample(torch.ones_like(image), window) > 0.5
    assert (out[~inside] == 0).all()
    values = out[inside]
    assert values.min() >= 0 and values.max() <= 1 and values.max() > 0.9
    assert datasets.get_pad_mode() == "zeros"


def test_heart_mask_component_drops_stray_label():
    label = torch.zeros(4, 30, 30)
    label[:, 10:20, 10:20] = 2                          # heart (ACDC myocardium)
    label[1, 0:2, 27:30] = 3                            # stray LV-cavity blob far away
    bbox = heart_mask(label, "ACDC", "bbox")
    comp = heart_mask(label, "ACDC", "component")
    assert bbox[1, 0, 28] and not comp[1, 0, 28]
    assert comp.sum() == (label == 2).sum()


def test_precrop_keeps_heart_and_centres_crop():
    n, size = 4, 64
    x = torch.rand(n, 1, size, size)
    y = torch.zeros(n, 1, size, size)
    y[:, :, 10:20, 12:22] = 1.0                         # heart off-centre
    gen = torch.Generator().manual_seed(1)
    crop = PreCrop(allowed=torch.ones(n, dtype=torch.bool),
                   image_box=torch.tensor([[0., size, 0., size]] * n), pitch_mm=1.0,
                   generator=gen, probability=1.0, size_mm=(20.0, 30.0))
    out_x, out_y = crop(x, y, torch.arange(n))
    assert torch.equal(out_y.sum(dim=(1, 2, 3)), y.sum(dim=(1, 2, 3)))   # heart intact
    assert (out_x == 0).float().mean() > 0.6                            # mostly empty frame
    centre = (size - 1) / 2
    ys, xs = torch.nonzero(out_x[0, 0] > 0, as_tuple=True)
    assert abs((ys.min() + ys.max()).item() / 2 - centre) <= 1.0
    assert abs((xs.min() + xs.max()).item() / 2 - centre) <= 1.0


def test_precrop_respects_allowed():
    x = torch.rand(2, 1, 32, 32)
    y = torch.zeros(2, 1, 32, 32)
    y[:, :, 10:15, 10:15] = 1
    crop = PreCrop(allowed=torch.tensor([False, False]),
                   image_box=torch.tensor([[0., 32, 0., 32]] * 2), pitch_mm=1.0,
                   generator=torch.Generator().manual_seed(0), probability=1.0)
    out_x, out_y = crop(x, y, torch.arange(2))
    assert torch.equal(out_x, x) and torch.equal(out_y, y)


def test_coupling_modes():
    from cardiomri_gpu import coupling
    from cardiomri_gpu.edt import normalized_distance_channel
    prob = torch.zeros(2, 1, 40, 40)
    prob[:, :, 15:25, 15:25] = 1.0
    try:
        coupling.set_coupling("standard")
        out = coupling.myo_channels(prob)
        assert torch.equal(out[:, :1], prob)
        assert torch.equal(out[:, 1:], normalized_distance_channel(prob, 0.5, (1.0, 1.0)))
        coupling.set_coupling("none")
        assert not coupling.myo_channels(prob).any()
        coupling.set_coupling("dilate")
        wide = coupling.myo_channels(prob)[:, :1]
        assert wide.sum() > prob.sum() and wide[0, 0, 10, 15] == 1 and wide[0, 0, 9, 15] == 0
    finally:
        coupling.set_coupling("standard")
