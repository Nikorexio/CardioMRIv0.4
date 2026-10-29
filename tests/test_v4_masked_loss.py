"""Stage 5d: ignore-index path of ``fibroseg_energy`` (pseudo-labels the teacher was not sure of)."""
from __future__ import annotations

import pytest
import torch

from cardiomri_gpu.losses import (IGNORE_INDEX, boundary_gradient_loss, fibroseg_energy,
                                  masked_boundary_gradient_loss, masked_soft_dice,
                                  masked_weighted_cross_entropy, soft_dice_from_probs,
                                  weighted_cross_entropy)
from cardiomri_gpu.models import dirichlet_outputs


def batch(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    output = dirichlet_outputs(torch.randn(3, 3, 16, 16, generator=g), 3)
    target = torch.randint(0, 3, (3, 16, 16), generator=g)
    return output, target


def test_no_ignored_pixel_is_the_original_loss():
    output, target = batch()
    weights = torch.tensor([0.2, 1.0, 3.0])
    total, parts = fibroseg_energy(output, target, class_weights=weights)
    valid = torch.ones_like(target, dtype=torch.bool)
    assert parts["dice"] == pytest.approx(float(masked_soft_dice(output["probs"], target, valid)), abs=1e-6)
    assert parts["wce"] == pytest.approx(float(masked_weighted_cross_entropy(
        output["probs"], target, valid, weights)), abs=1e-6)
    assert parts["boundary"] == pytest.approx(float(masked_boundary_gradient_loss(
        output["probs"], target, valid)), abs=1e-6)


@pytest.mark.parametrize("weights", [None, torch.tensor([0.2, 1.0, 3.0])])
def test_ignored_slice_equals_loss_on_the_other_slices(weights):
    output, target = batch(1)
    masked = target.clone()
    masked[2] = IGNORE_INDEX
    valid = masked != IGNORE_INDEX
    safe = torch.where(valid, masked, torch.zeros_like(masked))
    probs = output["probs"]
    assert float(masked_soft_dice(probs, safe, valid)) == pytest.approx(
        float(soft_dice_from_probs(probs[:2], target[:2])), abs=1e-6)
    assert float(masked_weighted_cross_entropy(probs, safe, valid, weights)) == pytest.approx(
        float(weighted_cross_entropy(probs[:2], target[:2], weights)), abs=1e-6)
    assert float(masked_boundary_gradient_loss(probs, safe, valid)) == pytest.approx(
        float(boundary_gradient_loss(probs[:2], target[:2])), abs=1e-6)
    total, _ = fibroseg_energy(output, masked, class_weights=weights)
    assert torch.isfinite(total)


def test_ignored_pixels_get_no_label_gradient():
    logits = torch.randn(1, 3, 8, 8, requires_grad=True)
    target = torch.randint(0, 3, (1, 8, 8))
    target[0, :, 4:] = IGNORE_INDEX
    valid = target != IGNORE_INDEX
    safe = torch.where(valid, target, torch.zeros_like(target))
    probs = dirichlet_outputs(logits, 3)["probs"]
    loss = masked_weighted_cross_entropy(probs, safe, valid) + masked_soft_dice(probs, safe, valid)
    loss.backward()
    assert float(logits.grad[0, :, :, 5:].abs().max()) == 0.0
