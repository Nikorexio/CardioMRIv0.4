"""Stage 8: cumulative evidence fusion and the batched polar mapping."""
from __future__ import annotations

import numpy as np
import torch

from cardiomri_gpu import fusion, polar
from tests.test_v4_polar import ring


def test_gamma_zero_is_identity():
    p = torch.rand(3, 32, 32)
    u = torch.rand(3, 32, 32) * 0.5 + 0.1
    a, b = fusion.evidence(p, u)
    assert torch.allclose(fusion.fuse_grid(a, b, 2.0, 0.5, 0.0), p, atol=1e-6)
    assert torch.allclose(fusion.fuse_polar(a, b, 2.0, 1.0, 0.5, 0.0), p, atol=1e-6)


def test_constant_field_stays_constant_inside():
    p = torch.full((3, 40, 40), 0.3)
    u = torch.rand(3, 40, 40) * 0.5 + 0.1
    a, b = fusion.evidence(p, u)
    out = fusion.fuse_grid(a, b, 2.0, 1.0, 2.0)
    assert torch.allclose(out, p, atol=1e-5)          # zero padding removes evidence, it does not bias p


def test_slice_neighbours_formula():
    p = torch.rand(5, 4, 4)
    a, b = fusion.evidence(p, torch.full_like(p, 0.5))
    out = fusion.fuse_grid(a, b, 0.0, 0.5, 1.0)          # sigma 0: only the slices +-1, same pixel
    expected = (p[2] + 1.0 * (p[1] + p[3]) / 2) / 2.0
    assert torch.allclose(out[2], expected, atol=1e-5)


def test_isolated_spot_is_pulled_towards_neighbours():
    p = torch.zeros(1, 21, 21)
    p[0, 10, 10] = 1.0
    a, b = fusion.evidence(p.clamp(0.01, 0.99), torch.full_like(p, 0.3))
    out = fusion.fuse_grid(a, b, 1.0, 0.0, 1.0)
    assert out[0, 10, 10] < 0.6 and out[0, 10, 11] > 0.02


def test_polar_stack_matches_slice_functions():
    mask, _ = ring()
    frames = [polar.slice_frame(mask), None, polar.slice_frame(mask)]
    vol = torch.rand(3, 192, 192)
    stack = polar.PolarStack(frames, vol.shape, "cpu")
    assert torch.allclose(stack.to_polar(vol), polar.to_polar(vol, frames), atol=1e-6)
    assert torch.equal(stack.add_from_polar(vol, torch.zeros(3, polar.N_ANGLES, polar.N_DEPTH)), vol)
    delta = torch.rand(3, polar.N_ANGLES, polar.N_DEPTH)
    ref = polar.from_polar(delta, frames, torch.zeros_like(vol)) + vol
    assert torch.allclose(stack.add_from_polar(vol, delta), ref, atol=1e-5)
    assert torch.equal(stack.add_from_polar(vol, delta)[1], vol[1])
