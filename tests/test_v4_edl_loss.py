"""Stage 7c: KL on misleading evidence only (Sensoy et al. 2018) and the expected log loss."""
from __future__ import annotations

import torch

from cardiomri_gpu.losses import dirichlet_kl_uniform, expected_log_loss, fibroseg_energy, one_hot


def test_target_only_evidence_is_not_penalised():
    target = torch.randint(0, 3, (2, 8, 8))
    alpha = 1 + 20 * one_hot(target, 3)                     # evidence only on the true class
    tilde = one_hot(target, 3) + (1 - one_hot(target, 3)) * alpha
    assert float(dirichlet_kl_uniform(tilde)) < 1e-6
    assert float(dirichlet_kl_uniform(alpha)) > 1.0         # the old (full) KL penalises it


def test_default_mode_unchanged_and_expected_log_depends_on_strength():
    target = torch.randint(0, 3, (2, 8, 8))
    logits = torch.randn(2, 3, 8, 8)
    alpha = 1 + torch.nn.functional.softplus(logits)
    out = {"probs": alpha / alpha.sum(1, keepdim=True), "alpha": alpha}
    a, _ = fibroseg_energy(out, target)
    b, _ = fibroseg_energy(out, target, kl_mode="full", kl_scale=1.0, expected_log_weight=0.0)
    assert torch.equal(a, b)
    strong = {"probs": out["probs"], "alpha": alpha * 10}    # same mean, larger S
    assert float(expected_log_loss(strong["alpha"], target)) != float(expected_log_loss(alpha, target))
    total, parts = fibroseg_energy(out, target, kl_mode="misleading", kl_scale=0.5, expected_log_weight=0.3)
    assert torch.isfinite(total) and "expected_log" in parts
