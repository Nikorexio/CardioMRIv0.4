"""Timing and numerical-agreement helpers for the CPU/GPU comparison.

Two distinct questions are answered here and must not be mixed up:

*Numerics* -- given the same inputs and the same weights, how far apart are the
CPU and GPU results?  Floating-point addition is not associative and the two
devices reduce in different orders, so the honest answer is a tolerance, never
"identical".  :func:`compare_tensors` reports the spread; what matters is whether
it stays at the level of the arithmetic (1e-6 relative for fp32, ~1e-2 for bf16)
or grows into something that changes a decision.

*Performance* -- how long the same work takes.  Every measurement warms up first
(cuDNN autotuning, allocator, JIT), synchronises the device before and after, and
reports the median of repeated runs rather than a single sample.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Sequence

import torch


@dataclass
class Agreement:
    """Numerical agreement between two tensors."""

    max_abs: float
    mean_abs: float
    max_rel: float
    rmse: float
    correlation: float
    shape: tuple[int, ...]
    dtype_a: str
    dtype_b: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_tensors(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> Agreement:
    """Elementwise agreement, computed in float64 on the host."""
    x = a.detach().to("cpu", torch.float64).reshape(-1)
    y = b.detach().to("cpu", torch.float64).reshape(-1)
    if x.numel() != y.numel():
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    difference = (x - y).abs()
    scale = torch.maximum(x.abs(), y.abs()).clamp_min(eps)
    if x.numel() > 1 and float(x.std()) > 0 and float(y.std()) > 0:
        correlation = float(torch.corrcoef(torch.stack([x, y]))[0, 1])
    else:
        correlation = float("nan")
    return Agreement(
        max_abs=float(difference.max()),
        mean_abs=float(difference.mean()),
        max_rel=float((difference / scale).max()),
        rmse=float(difference.pow(2).mean().sqrt()),
        correlation=correlation,
        shape=tuple(a.shape),
        dtype_a=str(a.dtype),
        dtype_b=str(b.dtype),
    )


def compare_state_dicts(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]
                        ) -> dict[str, Agreement]:
    if set(a) != set(b):
        raise ValueError("state dicts have different keys")
    return {key: compare_tensors(a[key], b[key]) for key in sorted(a)}


def worst(agreements: dict[str, Agreement], field: str = "max_abs") -> tuple[str, float]:
    """Name and value of the worst entry -- what a report should quote."""
    if not agreements:
        return "", float("nan")
    key = max(agreements, key=lambda k: getattr(agreements[k], field))
    return key, float(getattr(agreements[key], field))


@dataclass
class Timing:
    label: str
    device: str
    iterations: int
    median_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    items: int = 0
    peak_memory_mb: float = 0.0

    @property
    def items_per_second(self) -> float:
        if self.items <= 0 or self.median_ms <= 0:
            return float("nan")
        return float(self.items * 1000.0 / self.median_ms)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["items_per_second"] = self.items_per_second
        return data


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_callable(function: Callable[[], Any], device: torch.device, label: str,
                  iterations: int = 20, warmup: int = 5, items: int = 0) -> Timing:
    """Median wall time of ``function`` with warm-up and explicit synchronisation."""
    for _ in range(max(0, warmup)):
        function()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples: list[float] = []
    for _ in range(max(1, iterations)):
        start = time.perf_counter()
        function()
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    peak = (torch.cuda.max_memory_allocated(device) / 1024 ** 2
            if device.type == "cuda" else 0.0)
    return Timing(label, str(device), len(samples), statistics.median(samples),
                  statistics.fmean(samples), min(samples), max(samples), items, peak)


def time_forward(model: torch.nn.Module, inputs: torch.Tensor, device: torch.device,
                 label: str, iterations: int = 20, warmup: int = 5,
                 autocast=None) -> Timing:
    model.eval()

    def step() -> None:
        with torch.no_grad():
            if autocast is None:
                model(inputs)
            else:
                with autocast():
                    model(inputs)

    return time_callable(step, device, label, iterations, warmup, items=int(inputs.shape[0]))


def time_training_step(model: torch.nn.Module, inputs: torch.Tensor,
                       loss_fn: Callable[[Any], torch.Tensor], device: torch.device,
                       label: str, lr: float = 1e-3, iterations: int = 20,
                       warmup: int = 5, autocast=None) -> Timing:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    def step() -> None:
        with (autocast() if autocast is not None else _null()):
            output = model(inputs)
        loss = loss_fn(output)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return time_callable(step, device, label, iterations, warmup, items=int(inputs.shape[0]))


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def speedup(reference: Timing, candidate: Timing) -> float:
    """How many times faster ``candidate`` is than ``reference``."""
    if candidate.median_ms <= 0:
        return float("nan")
    return float(reference.median_ms / candidate.median_ms)


def summarize(timings: Sequence[Timing]) -> list[dict[str, Any]]:
    return [t.to_dict() for t in timings]
