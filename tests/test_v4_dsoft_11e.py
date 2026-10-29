"""Stage 11e: soft scar-contour target and the soft evidential objective."""
import torch

from cardiomri_gpu.losses import fibroseg_energy, fibroseg_energy_soft, soft_scar_target
from cardiomri_gpu.models import dirichlet_outputs


def labels():
    y = torch.zeros(2, 24, 24, dtype=torch.long)
    y[:, 4:20, 4:20] = 1
    y[0, 8:16, 8:12] = 2
    return y


def test_soft_target_profile_and_sums():
    y = labels()
    t = soft_scar_target(y, 1.0)
    assert torch.allclose(t.sum(1), torch.ones(2, 24, 24))
    assert torch.equal(t[:, 0], (y == 0).float())                       # outside class stays hard
    row = t[0, 2, 12]                                                  # scar columns 8..11, myocardium elsewhere
    assert abs(float(row[8]) - 0.6915) < 1e-3 and abs(float(row[9]) - 0.9332) < 1e-3
    assert abs(float(row[7]) - 0.3085) < 1e-3 and abs(float(row[6]) - 0.0668) < 1e-3
    assert float(row[5]) == 0.0 and float(row[10]) == float(row[9])
    assert float(t[1, 2].abs().sum()) == 0.0                           # no scar -> no soft scar


def test_small_sigma_equals_7c_objective():
    torch.manual_seed(0)
    y = labels()
    out = dirichlet_outputs(torch.randn(2, 3, 24, 24), 3)
    w = torch.tensor([1.0, 2.0, 5.0])
    soft, _ = fibroseg_energy_soft(out, y, sigma=1e-4, class_weights=w, kl_scale=0.7, expected_log_weight=0.3)
    hard, _ = fibroseg_energy(out, y, class_weights=w, kl_mode="misleading", kl_scale=0.7, expected_log_weight=0.3)
    assert torch.allclose(soft, hard, atol=1e-5)


def test_soft_objective_differentiable():
    y = labels()
    logits = torch.randn(2, 3, 24, 24, requires_grad=True)
    total, _ = fibroseg_energy_soft(dirichlet_outputs(logits, 3), y, 1.0)
    total.backward()
    assert torch.isfinite(total) and logits.grad is not None
