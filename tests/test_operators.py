"""Differential operators, regularisers and losses.

Two kinds of check: mathematical properties that must hold by construction
(adjointness of grad/div, CFL stability, mass conservation), and agreement with
the reference implementation of v0.3.1.post1 where it is available.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu import losses, paths, regularizers
from cardiomri_gpu.models import ScarSegNet, dirichlet_outputs
from cardiomri_gpu.pde import (AnisotropicDiffusion, diffuse, divergence, edge_weights,
                               spatial_gradients, stable_dt)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
REFERENCE = paths.get("v031_reference")


def _reference_module(name: str):
    if not (REFERENCE / "cardiomri").is_dir():
        pytest.skip("reference package v0.3.1.post1 not available")
    sys.path.insert(0, str(REFERENCE))
    import importlib

    return importlib.import_module(name)


@pytest.mark.parametrize("device", DEVICES)
def test_gradient_divergence_are_adjoint(device):
    """<grad f, u> == -<f, div u> for the discrete pair with Neumann edges.

    If this fails the diffusion is not a gradient flow of the energy and the
    whole variational story is wrong, so it is the first thing to check.
    """
    generator = torch.Generator().manual_seed(0)
    spacing = (1.4583, 0.9)
    field = torch.randn((2, 3, 12, 14), generator=generator).to(device)
    fluxes = [torch.randn((2, 3, 11, 14), generator=generator).to(device),
              torch.randn((2, 3, 12, 13), generator=generator).to(device)]
    gradients = spatial_gradients(field, spacing)
    left = sum(float((g * u).sum()) for g, u in zip(gradients, fluxes))
    right = -float((field * divergence(fluxes, field, spacing)).sum())
    assert left == pytest.approx(right, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_diffusion_conserves_mass_and_is_stable(device):
    """Zero-flux boundaries -> the integral is conserved; CFL -> no blow-up."""
    generator = torch.Generator().manual_seed(1)
    field = torch.softmax(torch.randn((2, 3, 24, 24), generator=generator), dim=1).to(device)
    image = torch.rand((2, 1, 24, 24), generator=generator).to(device)
    out = diffuse(field, image, (1.0, 1.0), steps=25)
    assert float(out.sum()) == pytest.approx(float(field.sum()), rel=1e-4)
    assert float(out.max()) <= float(field.max()) + 1e-5
    assert float(out.min()) >= float(field.min()) - 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_diffusion_smooths_but_respects_edges(device):
    """A step edge in the image must survive; flat noise must be damped."""
    field = torch.zeros((1, 1, 32, 32), device=device)
    field[..., :16] = 1.0
    image = field.clone()
    strong = diffuse(field, image, (1.0, 1.0), steps=40, eta=500.0)
    weak = diffuse(field, torch.zeros_like(image), (1.0, 1.0), steps=40, eta=500.0)
    jump_strong = float(strong[0, 0, 16, 15] - strong[0, 0, 16, 16])
    jump_weak = float(weak[0, 0, 16, 15] - weak[0, 0, 16, 16])
    assert jump_strong > jump_weak


@pytest.mark.parametrize("device", DEVICES)
def test_stable_dt_respects_cfl(device):
    weights = [torch.full((1, 1, 8, 7), 2.0, device=device),
               torch.full((1, 1, 7, 8), 2.0, device=device)]
    spacing = (1.0, 0.5)
    bound = float(stable_dt(weights, spacing, safety=1.0))
    assert bound == pytest.approx(1.0 / (2 * (2.0 / 1.0 + 2.0 / 0.25)), rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_diffusion_layer_is_differentiable(device):
    layer = AnisotropicDiffusion(steps=3).to(device)
    field = torch.softmax(torch.randn((2, 3, 16, 16), device=device, requires_grad=True), dim=1)
    image = torch.rand((2, 1, 16, 16), device=device)
    out = layer(field, image, (1.0, 1.0))
    out.sum().backward()
    assert layer.log_eta.grad is not None
    assert torch.isfinite(layer.log_eta.grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_rh_scales_with_physical_spacing(device):
    """R_h is normalised by h, so halving the step quadruples the energy."""
    generator = torch.Generator().manual_seed(2)
    probs = torch.softmax(torch.randn((2, 3, 16, 16), generator=generator), dim=1).to(device)
    coarse = float(regularizers.step_normalized_rh(probs, (2.0, 2.0)))
    fine = float(regularizers.step_normalized_rh(probs, (1.0, 1.0)))
    assert fine == pytest.approx(4 * coarse, rel=1e-5)


def test_regularizers_match_reference():
    reference = _reference_module("cardiomri.regularizers")
    generator = torch.Generator().manual_seed(3)
    probs = torch.softmax(torch.randn((3, 3, 20, 20), generator=generator), dim=1)
    image = torch.rand((3, 1, 20, 20), generator=generator)
    spacing = (1.4583, 0.9)
    assert float(regularizers.step_normalized_rh(probs, spacing)) == pytest.approx(
        float(reference.step_normalized_rh(probs, spacing)), rel=1e-6)
    reference_weights = reference.edge_weights(image, spacing, eta=5.0)
    our_weights = edge_weights(image, spacing, eta=5.0)
    for a, b in zip(reference_weights, our_weights):
        assert torch.allclose(a, b, atol=1e-6)
    assert float(regularizers.weighted_dirichlet_energy(probs, our_weights, spacing)) == \
        pytest.approx(float(reference.weighted_dirichlet_energy(probs, reference_weights, spacing)),
                      rel=1e-6)


def test_losses_match_reference():
    reference = _reference_module("cardiomri.losses")
    generator = torch.Generator().manual_seed(4)
    logits = torch.randn((3, 3, 16, 16), generator=generator)
    target = torch.randint(0, 3, (3, 16, 16), generator=generator)
    out = dirichlet_outputs(logits, 3)
    assert float(losses.dirichlet_kl_uniform(out["alpha"])) == pytest.approx(
        float(reference.dirichlet_kl_uniform(out["alpha"])), rel=1e-6)
    assert float(losses.expected_log_loss(out["alpha"], target)) == pytest.approx(
        float(reference.expected_log_loss(out["alpha"], target)), rel=1e-6)
    ours, _ = losses.fibroseg_energy(out, target, (1.0, 1.0))
    theirs, _ = reference.fibroseg_loss(out, target, (1.0, 1.0))
    assert float(ours) == pytest.approx(float(theirs), rel=1e-6)


def test_deterministic_nll_matches_torch():
    """The hand-written weighted NLL must equal F.cross_entropy, gradients included."""
    import torch.nn.functional as F

    generator = torch.Generator().manual_seed(5)
    logits = torch.randn((3, 3, 16, 16), generator=generator, requires_grad=True)
    target = torch.randint(0, 3, (3, 16, 16), generator=generator)
    weights = torch.tensor([0.159, 0.4353, 2.4057])
    expected = F.cross_entropy(logits, target, weight=weights)
    got = losses.negative_log_likelihood(F.log_softmax(logits, dim=1), target, weights)
    assert float(expected.detach()) == pytest.approx(float(got.detach()), rel=1e-5)
    grad_expected = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    grad_got = torch.autograd.grad(got, logits)[0]
    assert torch.allclose(grad_expected, grad_got, atol=1e-8)


def test_model_state_dict_is_reference_compatible():
    """A v0.3.1.post1 checkpoint must load here without conversion."""
    module = _reference_module("cardiomri.models.fibrosegnet")
    torch.manual_seed(6)
    ours = ScarSegNet(channels=(8, 16, 32, 64), num_classes=3, cbam_reduction=8).eval()
    theirs = module.ScarSegNet(channels=(8, 16, 32, 64), num_classes=3, cbam_reduction=8).eval()
    theirs.load_state_dict(ours.state_dict(), strict=True)
    inputs = torch.randn((2, 3, 32, 32))
    with torch.no_grad():
        assert torch.allclose(ours(inputs)["probs"], theirs(inputs)["probs"], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_gpu_forward_agreement_fp32():
    """Pure fp32 (TF32 off) CPU vs GPU must agree to fp32 round-off."""
    from cardiomri_gpu.determinism import set_tf32

    set_tf32(False)
    torch.manual_seed(7)
    model = ScarSegNet(channels=(8, 16, 32, 64), num_classes=3, cbam_reduction=8).eval()
    gpu_model = ScarSegNet(channels=(8, 16, 32, 64), num_classes=3, cbam_reduction=8).eval().cuda()
    gpu_model.load_state_dict(model.state_dict())
    inputs = torch.randn((4, 3, 32, 32))
    with torch.no_grad():
        difference = (model(inputs)["probs"] - gpu_model(inputs.cuda())["probs"].cpu()).abs().max()
    assert float(difference) < 1e-5
