"""Stage 5g: the untrained 3D refinement returns the 2D scar map; loss and augmentation are consistent."""
from __future__ import annotations

import torch

from cardiomri_gpu.refine3d import ScarRefine3D, augment_volume, refine_loss


def test_untrained_network_returns_the_2d_scar_map():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 5, 32, 32)
    net = ScarRefine3D().eval()
    with torch.no_grad():
        prob = torch.sigmoid(net(x))
    assert torch.allclose(prob[:, 0], x[:, 2].clamp(1e-4, 1 - 1e-4), atol=1e-5)


def test_slices_mix_and_shapes():
    net = ScarRefine3D()
    torch.nn.init.normal_(net.delta.weight)
    for s in (1, 2, 7, 10):
        assert net(torch.rand(1, 4, s, 64, 64)).shape == (1, 1, s, 64, 64)
    x = torch.rand(1, 4, 5, 32, 32)
    y = x.clone()
    y[:, :, 0] = 0                       # change slice 0 only -> slice 1 must change (3x1x1 mixing)
    with torch.no_grad():
        assert not torch.allclose(net(x)[:, :, 1], net(y)[:, :, 1])


def test_loss_without_scar_is_bce_only_and_finite():
    logit = torch.zeros(1, 1, 3, 8, 8)
    empty = torch.zeros_like(logit)
    assert torch.isclose(refine_loss(logit, empty), torch.log(torch.tensor(2.0)))
    full = empty.clone(); full[..., 2:4, 2:4] = 1
    assert refine_loss(logit, full) > refine_loss(logit, empty)


def test_augmentation_moves_image_and_label_together():
    g = torch.Generator().manual_seed(3)
    x = torch.zeros(4, 3, 16, 16)
    y = torch.zeros(3, 16, 16, dtype=torch.uint8)
    x[1:, 0, 2, 5] = 1.0                 # a marker in the probability channels, slice 0
    y[0, 2, 5] = 1
    for _ in range(20):
        xa, ya = augment_volume(x, y, g)
        assert torch.equal(xa[1] > 0.5, ya.bool()) and torch.equal(xa[2] > 0.5, ya.bool())
        assert torch.equal(xa[1:], xa[1:].clamp(0, 1))


def test_probability_only_augmentation_keeps_values():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(3, 4, 8, 8)
    y = torch.zeros(4, 8, 8, dtype=torch.uint8)
    for _ in range(10):
        xa, _ = augment_volume(x, y, g, intensity=False)
        assert torch.allclose(xa.flatten().sort().values, x.flatten().sort().values)


def test_v2_choice_prefers_fewer_epochs_on_ties():
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from v4_refine3d_v2 import GRID, choose
    dice = np.zeros((3, 4, len(GRID)))
    dice[1, :, 10] = 0.8
    dice[2, :, 10] = 0.8                  # same best at epochs 5 and 10 -> 5
    dice[0, :, 18] = 0.7
    got = choose(dice, [0, 5, 10])
    assert got["epochs"] == 5 and abs(got["scar"] - GRID[10]) < 1e-6
    dice[0, :, 18] = 0.9                  # the 2D input is best -> E* = 0
    assert choose(dice, [0, 5, 10])["epochs"] == 0
