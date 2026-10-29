"""Exact Euclidean distance transform, batched, on the compute device.

Why this module exists
----------------------
The CPU cascade calls ``scipy.ndimage.distance_transform_edt`` **inside the
training loop**, once per slice, to build the distance channel that ScarSegNet
consumes (see ``cardiomri/training.py`` and ``final_fixedroi_cpu.py``).  On a GPU
run that is the worst possible construct: every step copies the myocardium
probability to the host, blocks on a serial C routine, and copies the result
back.  It serialises the whole pipeline.  The same transform is computed here
for a whole batch, on the device, without a single synchronisation.

Algorithm
---------
Separable exact EDT (Felzenszwalb & Huttenlocher, 2012).  The squared distance
factorises over axes::

    D(y, x) = min_y' [ hy^2 (y-y')^2 + min_x' ( hx^2 (x-x')^2 + f(y', x') ) ]

so an N-D transform is N independent 1-D transforms.

* **First pass** (binary input): the 1-D problem degenerates to "index distance
  to the nearest zero along the axis", solved with two cumulative scans -- a
  handful of kernels, no loop over positions.
* **Remaining passes** (arbitrary non-negative input): the lower envelope of
  parabolas is evaluated by brute force along the axis, chunked so the temporary
  never exceeds a memory budget.  Brute force is O(n^2) work but *fully
  parallel*, which for the axis lengths used here (8...256) beats the O(n)
  sequential stack algorithm on a GPU by a wide margin.

Both passes are exact: results match ``scipy.ndimage.distance_transform_edt`` to
floating-point round-off (checked in ``tests/test_edt.py``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

# Stand-in for +inf.  A finite sentinel keeps every arithmetic path free of
# inf-inf NaNs and survives a low-precision autocast round-trip.
_BIG = 1.0e12


def _nearest_zero_distance(zero: torch.Tensor) -> torch.Tensor:
    """Index distance to the nearest ``True`` entry along the last axis.

    ``zero`` is the *background* indicator.  Rows without any background get
    ``_BIG``, the "unreachable" convention used by the envelope pass.
    """
    n = zero.shape[-1]
    idx = torch.arange(n, device=zero.device, dtype=torch.float32).expand(zero.shape)
    before = torch.where(zero, idx, torch.full_like(idx, -_BIG)).cummax(dim=-1).values
    after = torch.where(zero, idx, torch.full_like(idx, _BIG))
    after = after.flip(-1).cummin(dim=-1).values.flip(-1)
    return torch.minimum(idx - before, after - idx).clamp(0.0, _BIG)


def _envelope_min(values: torch.Tensor, step: float,
                  chunk_elements: int = 1 << 26) -> torch.Tensor:
    """``out[..., p] = min_q ( step^2 (p-q)^2 + values[..., q] )``.

    Chunked over ``p`` so the intermediate ``(rows, chunk, n)`` tensor stays
    within ``chunk_elements`` elements.
    """
    *lead, n = values.shape
    flat = values.reshape(-1, n)
    rows = max(flat.shape[0], 1)
    positions = torch.arange(n, device=values.device, dtype=values.dtype)
    scale = float(step) ** 2

    chunk = max(1, min(n, int(chunk_elements // max(rows * n, 1))))
    out = torch.empty_like(flat)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        offset = positions[start:stop].unsqueeze(1) - positions.unsqueeze(0)   # (c, n)
        cost = offset.mul(offset).mul_(scale)
        out[:, start:stop] = (flat.unsqueeze(1) + cost.unsqueeze(0)).amin(dim=-1)
    return out.reshape(*lead, n)


def _scipy_edt(mask: torch.Tensor, spacing: Sequence[float]) -> torch.Tensor | None:
    """SciPy fallback for the host path; returns ``None`` if SciPy is missing."""
    try:
        from scipy import ndimage
    except ImportError:  # pragma: no cover - SciPy is optional
        return None
    ndim = len(spacing)
    array = mask.detach().cpu().numpy() != 0
    if array.ndim == ndim:
        out = ndimage.distance_transform_edt(array, sampling=spacing)
    else:
        flat = array.reshape(-1, *array.shape[-ndim:])
        out = np.stack([ndimage.distance_transform_edt(one, sampling=spacing)
                        for one in flat]).reshape(array.shape)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)).to(mask.device)


def edt_squared(mask: torch.Tensor, spacing: Sequence[float] = (1.0, 1.0),
                chunk_elements: int = 1 << 26, backend: str = "auto") -> torch.Tensor:
    """Squared Euclidean distance from every non-zero voxel to the nearest zero.

    Matches ``scipy.ndimage.distance_transform_edt(mask, sampling=spacing) ** 2``.
    ``spacing`` refers to the trailing ``len(spacing)`` axes; any leading axes are
    treated as a batch.

    ``backend``:

    * ``"torch"`` -- the batched implementation described above, on any device;
    * ``"scipy"`` -- the reference serial transform;
    * ``"auto"`` (default) -- torch on an accelerator, SciPy on the host.

    The last choice is deliberate and worth stating plainly: the brute-force
    envelope is the right algorithm on a GPU (fully parallel, a handful of
    kernels) and the wrong one on a CPU (O(n^2) serial work).  A pipeline that
    also has to produce an honest CPU reference should use the best algorithm
    available on each device; the benchmark forces ``backend="torch"`` on both so
    the *same* algorithm is timed.
    """
    ndim = len(spacing)
    if backend not in {"auto", "torch", "scipy"}:
        raise ValueError(f"unknown EDT backend: {backend}")
    if backend == "scipy" or (backend == "auto" and mask.device.type == "cpu"):
        fallback = _scipy_edt(mask, spacing)
        if fallback is not None:
            return fallback.pow(2)
        if backend == "scipy":
            raise RuntimeError("EDT backend 'scipy' requested but SciPy is not installed")
    if mask.ndim < ndim:
        raise ValueError(f"mask has {mask.ndim} dims, spacing asks for {ndim}")
    first_axis = mask.ndim - ndim
    foreground = mask != 0

    # Pass 1 along the last axis (binary input).
    result = (_nearest_zero_distance(~foreground) * float(spacing[-1])).pow(2).clamp_max(_BIG)

    # Remaining axes: general lower envelope, applied after moving the axis last.
    for offset in range(ndim - 2, -1, -1):
        axis = first_axis + offset
        moved = result.transpose(axis, -1).contiguous()
        moved = _envelope_min(moved, float(spacing[offset]), chunk_elements)
        result = moved.transpose(axis, -1).contiguous()
    return result


def edt(mask: torch.Tensor, spacing: Sequence[float] = (1.0, 1.0),
        chunk_elements: int = 1 << 26, backend: str = "auto") -> torch.Tensor:
    """Euclidean distance transform with ``scipy`` semantics."""
    return edt_squared(mask, spacing, chunk_elements, backend).clamp_min(0).sqrt()


def binary_erosion(mask: torch.Tensor, ndim: int = 2) -> torch.Tensor:
    """Erosion by the connectivity-1 structuring element, ``border_value=0``.

    Matches ``scipy.ndimage.binary_erosion`` defaults, which is what the CPU
    HD95 uses to extract surfaces.
    """
    eroded = mask.clone()
    for offset in range(ndim):
        axis = mask.ndim - ndim + offset
        shifted_up = torch.roll(mask, shifts=1, dims=axis)
        shifted_down = torch.roll(mask, shifts=-1, dims=axis)
        index_first = [slice(None)] * mask.ndim
        index_first[axis] = slice(0, 1)
        index_last = [slice(None)] * mask.ndim
        index_last[axis] = slice(-1, None)
        shifted_up[tuple(index_first)] = False      # outside the image is background
        shifted_down[tuple(index_last)] = False
        eroded &= shifted_up & shifted_down
    return eroded


def surface(mask: torch.Tensor, ndim: int = 2) -> torch.Tensor:
    """Boundary voxels: ``mask XOR erosion(mask)``."""
    return torch.logical_xor(mask, binary_erosion(mask, ndim))


def seed_component(mask: torch.Tensor, seed: tuple[int, int], max_iterations: int = 512,
                   check_every: int = 32) -> torch.Tensor:
    """The 8-connected component of a 2-D mask that contains ``seed``.

    Implemented as masked dilation -- one 3x3 max-pool per iteration, confined to
    the mask -- which is a handful of cheap kernels rather than a labelling pass
    with a host-side union-find.  Convergence is checked only every
    ``check_every`` iterations, so the loop costs a few synchronisations in total
    and none per step.

    Used to make the CropNet ROI robust: the bounding box of the *union* of a
    thresholded prediction is destroyed by a single stray false-positive voxel,
    while the box of the component holding the strongest response is not.
    """
    if mask.ndim != 2:
        raise ValueError("expected a 2-D mask")
    current = torch.zeros_like(mask, dtype=torch.float32)
    current[seed[0], seed[1]] = 1.0
    allowed = mask.to(torch.float32)
    for iteration in range(int(max_iterations)):
        grown = torch.nn.functional.max_pool2d(current[None, None], 3, stride=1,
                                               padding=1)[0, 0] * allowed
        if (iteration + 1) % check_every == 0 and bool(torch.equal(grown, current)):
            break
        current = grown
    return current > 0


def normalized_distance_channel(probability: torch.Tensor, threshold: float = 0.5,
                                spacing: Sequence[float] | torch.Tensor = (1.0, 1.0)
                                ) -> torch.Tensor:
    """Distance channel fed to ScarSegNet, for a whole batch.

    Reproduces the CPU recipe ``d = edt(p >= 0.5); d /= d.max()`` with the maximum
    taken per sample, as in the CPU loop.  Shapes: ``(B, 1, H, W)`` in and out.

    ``spacing`` may be a per-sample ``(B, 2)`` tensor.  Per-sample physical steps
    only change the transform by an anisotropic scale, so instead of launching one
    transform per sample we run the batch at unit spacing and rescale -- exact
    when the two in-plane steps are equal, which holds for every EMIDEC ROI here.
    An explicitly anisotropic request falls back to grouping identical spacings.
    """
    if probability.ndim != 4 or probability.shape[1] != 1:
        raise ValueError("expected a (B, 1, H, W) probability map")
    with torch.no_grad():
        binary = probability.detach().float() >= float(threshold)
        if isinstance(spacing, torch.Tensor) and spacing.ndim == 2:
            distance = torch.empty_like(binary[:, 0], dtype=torch.float32)
            unique = torch.unique(spacing, dim=0)
            for row in unique:
                selector = (spacing == row).all(dim=1)
                step = (float(row[0]), float(row[1]))
                distance[selector] = edt(binary[selector, 0], step)
        else:
            step = (float(spacing[0]), float(spacing[1]))
            distance = edt(binary[:, 0], step)
        peak = distance.amax(dim=(-2, -1), keepdim=True)
        distance = torch.where(peak > 0, distance / peak.clamp_min(1e-8), distance)
    return distance.unsqueeze(1).to(probability.dtype)
