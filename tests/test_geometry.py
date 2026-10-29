"""Physical-space resampling.

These tests guard the property the whole cross-cohort result rests on: a fixed
physical window makes an object of a given size in millimetres occupy the same
number of pixels regardless of the acquisition pitch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.geometry import (centred_window, frame_window, mask_centre, resample,
                                    restore, window_to_source)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_same_physical_size_gives_same_pixel_size(device):
    """A 40 mm disc must span the same pixels at 1.4583 and at 0.7291 mm/px.

    This is the exact mismatch measured between EMIDEC and MyoPS (ratio 2.02 in
    pixels, 1.00 in millimetres); the window is what removes it.
    """
    spans = []
    for spacing in (1.4583, 0.7291):
        size = int(round(300.0 / spacing))
        centre = (size - 1) / 2.0
        ys = torch.arange(size, device=device, dtype=torch.float32).view(-1, 1)
        xs = torch.arange(size, device=device, dtype=torch.float32).view(1, -1)
        radius_mm = ((ys - centre) ** 2 + (xs - centre) ** 2).sqrt() * spacing
        disc = (radius_mm <= 20.0).float().unsqueeze(0)
        window = centred_window(centre, centre, (spacing, spacing), 140.0, 192)
        sampled = resample(disc, window, nearest=True)[0] > 0.5
        columns = torch.nonzero(sampled.any(dim=0), as_tuple=True)[0]
        spans.append(int(columns.max() - columns.min()) + 1)
    assert abs(spans[0] - spans[1]) <= 2, f"pixel spans differ: {spans}"


@pytest.mark.parametrize("device", DEVICES)
def test_pitch_is_independent_of_source_spacing(device):
    for spacing in (0.5, 0.7291, 1.4583, 2.0):
        window = centred_window(50.0, 50.0, (spacing, spacing), 140.0, 192)
        assert window.pitch_mm == pytest.approx(140.0 / 192)
        assert window.scale()[0] == pytest.approx(140.0 / 192 / spacing)


@pytest.mark.parametrize("device", DEVICES)
def test_roundtrip_is_exact_inside_the_window(device):
    """resample -> restore must return the original on a band-limited field.

    Only the interior is checked: the outermost ring of the restored window is
    blended with the zero padding by construction.
    """
    import torch.nn.functional as F

    height, width = 244, 138
    ys = torch.linspace(0, 1, height, device=device).view(-1, 1)
    xs = torch.linspace(0, 1, width, device=device).view(1, -1)
    smooth = (torch.sin(6 * ys) * torch.cos(5 * xs)).unsqueeze(0)
    window = centred_window(120.0, 70.0, (1.4583, 1.4583), 140.0, 192)
    back = restore(resample(smooth, window), window, (height, width))
    covered = (back != 0).float()
    interior = (-F.max_pool2d(-covered.unsqueeze(1), 5, stride=1, padding=2))[:, 0] > 0.5
    assert float((back - smooth).abs()[interior].max()) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_labels_stay_labels(device):
    generator = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 3, (2, 64, 64), generator=generator).to(device).float()
    window = centred_window(32.0, 32.0, (1.0, 1.0), 40.0, 48)
    sampled = resample(labels, window, nearest=True)
    assert set(sampled.unique().tolist()) <= {0.0, 1.0, 2.0}


@pytest.mark.parametrize("device", DEVICES)
def test_window_to_source_inverts_the_mapping(device):
    window = centred_window(100.0, 60.0, (1.4583, 0.9), 140.0, 192)
    half = (window.size - 1) / 2.0
    assert window_to_source(window, half, half) == pytest.approx((100.0, 60.0))
    # a point one output pixel to the right moves by exactly one pitch in mm
    _, x_right = window_to_source(window, half, half + 1)
    assert (x_right - 60.0) * window.spacing_x == pytest.approx(window.pitch_mm)


@pytest.mark.parametrize("device", DEVICES)
def test_frame_window_covers_requested_extent(device):
    window = frame_window((240, 256), (1.4583, 1.4583), 360.0, 256)
    assert window.extent_mm == 360.0
    assert window.centre_y == pytest.approx(119.5)
    assert window.centre_x == pytest.approx(127.5)


@pytest.mark.parametrize("device", DEVICES)
def test_mask_centre_is_the_box_centre(device):
    mask = torch.zeros((40, 50), dtype=torch.bool, device=device)
    mask[10:21, 20:31] = True
    assert mask_centre(mask) == pytest.approx((15.0, 25.0))


def test_empty_mask_falls_back_to_frame_centre():
    mask = torch.zeros((40, 50), dtype=torch.bool)
    assert mask_centre(mask) == pytest.approx((19.5, 24.5))
