import torch
from torch import nn

from cardiomri_gpu.datasets import percentile_scale
from cardiomri_gpu.edt import seed_component
from cardiomri_gpu.geometry import frame_window, mask_centre, resample, window_to_source
from cardiomri_gpu.inference import DEFAULT_ROI_RULE, locate_heart
from cardiomri_gpu.localize import candidate_components, centre_error_mm, locate


def legacy_peak(image, spacing, crop_net, full_extent_mm=360.0, full_size=256):
    """``inference.locate_heart`` as it was before 2026-09-23 -- the reference the
    'peak' rule must keep reproducing, so old runs stay reproducible."""
    frame = frame_window(image.shape[-2:], spacing, full_extent_mm, full_size)
    resampled = percentile_scale(resample(image, frame), 1.0, 99.0)
    probability = torch.sigmoid(crop_net.eval()(resampled.unsqueeze(1)).float())[:, 0].amax(dim=0)
    mask = probability >= 0.5
    if not bool(mask.any()):
        return (image.shape[-2] - 1) / 2.0, (image.shape[-1] - 1) / 2.0
    flat = int(torch.argmax(torch.where(mask, probability, torch.zeros_like(probability))))
    component = seed_component(mask, (flat // full_size, flat % full_size))
    return window_to_source(frame, *mask_centre(component))


def disc(size, cy, cx, r):
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return (((y - cy) ** 2 + (x - cx) ** 2) <= r * r).float()


class FixedMap(nn.Module):
    """Stand-in detector that returns a prescribed probability stack as logits."""

    def __init__(self, probability):
        super().__init__()
        self.logits = torch.logit(probability.clamp(1e-4, 1 - 1e-4)).unsqueeze(1)

    def forward(self, x):
        return self.logits


def frame_stack(slices=6, size=256):
    heart = disc(size, 128, 128, 25) * 0.95
    stack = heart.expand(slices, size, size).clone()
    return stack


def test_components_describe_mass_and_peak():
    stack = frame_stack()
    stack[2] += disc(256, 40, 40, 3) * 1.0      # small, very confident outlier
    components = candidate_components(stack.clamp(max=1.0))
    assert len(components) == 2
    heart = max(components, key=lambda c: c.mass)
    outlier = max(components, key=lambda c: c.peak)
    assert heart.area_px > 1000 and outlier.area_px < 50
    assert heart.persistence > outlier.persistence


def test_peak_rule_matches_production_and_mass_rule_ignores_hot_spot():
    stack = frame_stack()
    stack[2] = torch.maximum(stack[2], disc(256, 40, 40, 3))   # peak 1.0 > heart 0.95
    image = torch.rand(6, 256, 256)
    spacing = (360 / 256, 360 / 256)
    net = FixedMap(stack)
    reference = legacy_peak(image, spacing, net)
    peak, _ = locate(image, spacing, [net], "peak")
    production_peak = locate_heart(image, spacing, net, rule="peak")
    assert max(abs(a - b) for a, b in zip(production_peak, reference)) < 1e-6
    mass, _ = locate(image, spacing, [net], "mass")
    assert max(abs(a - b) for a, b in zip(peak, reference)) < 1e-6
    truth = (127.5, 127.5)
    assert centre_error_mm(peak, truth, spacing) > 100      # the production failure
    assert centre_error_mm(mass, truth, spacing) < 2


def test_freq_rule_removes_one_slice_blob_merged_with_heart():
    stack = frame_stack()
    # a blob touching the heart on one slice only: merges on the stack maximum
    stack[0] = torch.maximum(stack[0], disc(256, 88, 128, 22) * 0.9)
    image = torch.rand(6, 256, 256)
    spacing = (360 / 256, 360 / 256)
    net = FixedMap(stack)
    truth = (127.5, 127.5)
    mass, info = locate(image, spacing, [net], "mass")
    freq, _ = locate(image, spacing, [net], "freq")
    assert info["n_components"] == 1
    assert centre_error_mm(mass, truth, spacing) > 20
    assert centre_error_mm(freq, truth, spacing) < 2


def test_ensemble_averages_detectors():
    stack = frame_stack()
    image = torch.rand(6, 256, 256)
    spacing = (1.0, 1.0)
    good = FixedMap(stack)
    empty = FixedMap(torch.zeros_like(stack))
    frame = frame_window(image.shape[-2:], spacing, 360.0, 256)
    centre, info = locate(image, spacing, [good, empty], "mass")
    # mean probability 0.475 < 0.5 -> nothing detected -> frame-centre fallback
    assert info["fallback"] and info["n_components"] == 0
    assert frame.centre_y == centre[0]


def test_locate_heart_defaults_to_freq_and_accepts_an_ensemble():
    assert DEFAULT_ROI_RULE == "freq"
    stack = frame_stack()
    stack[0] = torch.maximum(stack[0], disc(256, 88, 128, 22) * 0.9)
    image = torch.rand(6, 256, 256)
    spacing = (360 / 256, 360 / 256)
    truth = (127.5, 127.5)
    net = FixedMap(stack)
    assert centre_error_mm(locate_heart(image, spacing, net), truth, spacing) < 2
    assert centre_error_mm(locate_heart(image, spacing, net, rule="peak"), truth, spacing) > 20
    assert centre_error_mm(locate_heart(image, spacing, [net, net]), truth, spacing) < 2
