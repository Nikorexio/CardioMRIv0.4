"""Stage 11c loss terms: transmural ray loss and the scar-boundary ignore band."""
import math

import torch

from cardiomri_gpu.losses import IGNORE_INDEX, scar_boundary_ignore, transmural_ray_loss


def ring(size=96, r_in=18.0, r_out=28.0):
    y, x = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32),
                          indexing="ij")
    c = (size - 1) / 2
    r = torch.sqrt((y - c) ** 2 + (x - c) ** 2)
    theta = torch.atan2(y - c, x - c)
    return r, theta, (r >= r_in) & (r <= r_out)


def probs_from(scar_prob: torch.Tensor) -> torch.Tensor:
    p = scar_prob.unsqueeze(0)
    return torch.stack([1 - p, torch.zeros_like(p), p], dim=1)          # (1, 3, H, W)


def test_transmural_zero_when_prediction_equals_scar():
    r, theta, wall = ring()
    target = wall.long()
    scar = wall & (theta.abs() < 0.8) & (r <= 23.0)                     # inner half of the wall in one sector
    target[scar] = 2
    loss = transmural_ray_loss(probs_from(scar.float()), target.unsqueeze(0))
    assert float(loss) < 0.03                                           # only bilinear edge effects


def test_transmural_penalises_shallow_scar():
    r, theta, wall = ring()
    target = wall.long()
    full = wall & (theta.abs() < 0.8)                                   # transmural scar in the sector
    target[full] = 2
    shallow = full & (r <= 21.0)                                        # prediction covers only the inner 30 %
    good = transmural_ray_loss(probs_from(full.float()), target.unsqueeze(0))
    bad = transmural_ray_loss(probs_from(shallow.float()), target.unsqueeze(0))
    sector_share = 1.6 / (2 * math.pi)
    assert float(bad) > float(good) + 0.5 * 0.7 * sector_share


def test_transmural_is_differentiable_and_skips_empty_slices():
    r, theta, wall = ring()
    target = torch.stack([wall.long(), torch.zeros_like(wall.long())])  # second slice: no myocardium
    p = torch.full((2, 3, *wall.shape), 1 / 3, requires_grad=True)
    loss = transmural_ray_loss(p, target)
    loss.backward()
    assert torch.isfinite(loss) and p.grad is not None and float(p.grad[1].abs().sum()) == 0.0


def test_band_only_at_scar_boundary():
    target = torch.zeros(1, 20, 20, dtype=torch.long)
    target[0, 2:18, 2:18] = 1
    target[0, 6:14, 6:14] = 2
    out = scar_boundary_ignore(target, 1)
    band = out == IGNORE_INDEX
    assert band[0, 5:15, 5:15].sum() == 10 * 10 - 6 * 6                 # ring of width 2 around the scar edge
    assert not band[0, 8:12, 8:12].any() and not band[0, :4].any()
    assert (out[~band] == target[~band]).all()
    assert torch.equal(scar_boundary_ignore(target, 0), target)
