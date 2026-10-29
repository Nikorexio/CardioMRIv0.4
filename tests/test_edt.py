"""The device EDT must equal SciPy exactly -- it replaces it inside the model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.edt import binary_erosion, edt, normalized_distance_channel, surface

ndimage = pytest.importorskip("scipy.ndimage")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def reference_2d(mask: np.ndarray, spacing) -> np.ndarray:
    return np.stack([ndimage.distance_transform_edt(m, sampling=spacing) for m in mask])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,spacing", [
    ((5, 32, 32), (1.0, 1.0)),
    ((3, 40, 24), (1.4583, 1.4583)),
    ((4, 28, 36), (2.0, 0.5)),
])
def test_matches_scipy_2d(device, shape, spacing):
    generator = torch.Generator().manual_seed(0)
    mask = torch.rand(shape, generator=generator) > 0.6
    expected = reference_2d(mask.numpy(), spacing)
    got = edt(mask.to(device), spacing).cpu().numpy()
    assert np.allclose(expected, got, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_matches_scipy_3d(device):
    generator = torch.Generator().manual_seed(1)
    mask = torch.rand((32, 32, 8), generator=generator) > 0.7
    spacing = (1.4583, 1.4583, 10.0)
    expected = ndimage.distance_transform_edt(mask.numpy(), sampling=spacing)
    got = edt(mask.to(device), spacing).cpu().numpy()
    assert np.allclose(expected, got, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_all_foreground_and_all_background(device):
    """Degenerate masks must not produce NaN."""
    full = torch.ones((2, 16, 16), dtype=torch.bool, device=device)
    empty = torch.zeros((2, 16, 16), dtype=torch.bool, device=device)
    assert torch.isfinite(edt(full, (1.0, 1.0))).all()
    assert float(edt(empty, (1.0, 1.0)).max()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_binary_erosion_matches_scipy(device):
    generator = torch.Generator().manual_seed(2)
    mask = torch.rand((6, 24, 24), generator=generator) > 0.4
    expected = np.stack([ndimage.binary_erosion(m) for m in mask.numpy()])
    got = binary_erosion(mask.to(device), 2).cpu().numpy()
    assert np.array_equal(expected, got)


@pytest.mark.parametrize("device", DEVICES)
def test_surface_is_boundary(device):
    mask = torch.zeros((1, 16, 16), dtype=torch.bool, device=device)
    mask[0, 4:12, 4:12] = True
    boundary = surface(mask, 2)
    assert int(boundary.sum()) == 8 * 8 - 6 * 6
    assert not bool(boundary[0, 7, 7])


@pytest.mark.parametrize("device", DEVICES)
def test_distance_channel_matches_cpu_recipe(device):
    """Batched channel == the per-slice SciPy recipe used by the CPU pipeline."""
    generator = torch.Generator().manual_seed(3)
    probability = torch.rand((5, 1, 32, 32), generator=generator)
    expected = []
    for one in probability[:, 0].numpy():
        distance = ndimage.distance_transform_edt(one >= 0.5).astype(np.float32)
        if distance.max() > 0:
            distance = distance / distance.max()
        expected.append(distance)
    got = normalized_distance_channel(probability.to(device), 0.5, (1.0, 1.0))
    assert np.allclose(np.stack(expected), got[:, 0].cpu().numpy(), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_and_gpu_agree():
    generator = torch.Generator().manual_seed(4)
    mask = torch.rand((8, 48, 48), generator=generator) > 0.5
    assert torch.allclose(edt(mask, (1.1, 0.9)), edt(mask.cuda(), (1.1, 0.9)).cpu(), atol=1e-5)
