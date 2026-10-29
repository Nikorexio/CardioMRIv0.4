"""Seeding, determinism and device selection.

A CPU/GPU comparison is only meaningful if everything except the device is
pinned: weight initialisation, batch order, augmentation draws.  The helpers
here make that explicit rather than implicit.

Note on what "deterministic" can mean on a GPU:

* **Run-to-run determinism on the same device** is achievable and is what
  ``configure_determinism(strict=True)`` gives (deterministic cuDNN algorithms,
  no TF32, fixed workspace).
* **Bit-identical results to the CPU** are *not* achievable and never will be:
  floating-point addition is not associative and the GPU reduces in a different
  order.  The comparison harness therefore reports tolerances, not equality.
"""
from __future__ import annotations

import os
import platform
import random
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import torch


@dataclass
class DeviceInfo:
    device: str
    name: str
    capability: str = ""
    total_memory_gb: float = 0.0
    torch_version: str = ""
    cuda_version: str = ""
    cudnn_version: str = ""
    cpu: str = ""
    cpu_threads: int = 0
    platform: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int = 2026) -> None:
    """Seed Python, NumPy and torch (all devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def configure_determinism(strict: bool = False, allow_tf32: bool | None = None) -> None:
    """Configure the cuDNN/matmul backends.

    ``strict=True``  -- reproducible run-to-run, no TF32, deterministic kernels.
    ``strict=False`` -- performance mode: cuDNN autotuning and (unless overridden)
    TF32 matmuls, which is what a production GPU pipeline should use.
    """
    use_tf32 = (not strict) if allow_tf32 is None else bool(allow_tf32)
    torch.backends.cudnn.benchmark = not strict
    torch.backends.cudnn.deterministic = strict
    set_tf32(use_tf32)
    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - older torch
            pass
    else:
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:  # pragma: no cover
            pass


def set_tf32(enabled: bool) -> None:
    """Enable/disable TF32 for convolutions and matmuls.

    torch 2.9 deprecated ``allow_tf32`` in favour of the ``fp32_precision``
    knobs; both are set so the behaviour is identical on either version.  This
    matters for the CPU/GPU comparison: cuDNN enables TF32 convolutions *by
    default*, which alone moves the result by ~5e-5 -- two orders of magnitude
    more than true fp32 round-off.
    """
    precision = "tf32" if enabled else "ieee"
    applied = 0
    for target, attribute in ((getattr(torch.backends.cudnn, "conv", None), "fp32_precision"),
                              (torch.backends.cuda.matmul, "fp32_precision")):
        if target is not None and hasattr(target, attribute):
            setattr(target, attribute, precision)
            applied += 1
    if applied < 2:  # pragma: no cover - torch < 2.9 only has the legacy switches
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled


def resolve_device(requested: str = "auto") -> torch.device:
    """``auto`` picks CUDA when present, otherwise CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def describe_device(device: torch.device) -> DeviceInfo:
    """Collect everything a benchmark report needs to be interpretable."""
    info = DeviceInfo(
        device=str(device),
        name="CPU",
        torch_version=torch.__version__,
        cuda_version=str(torch.version.cuda),
        cpu=platform.processor() or platform.machine(),
        cpu_threads=int(torch.get_num_threads()),
        platform=f"{platform.system()} {platform.release()}",
    )
    if device.type == "cuda":
        index = device.index or 0
        properties = torch.cuda.get_device_properties(index)
        info.name = properties.name
        info.capability = f"sm_{properties.major}{properties.minor}"
        info.total_memory_gb = round(properties.total_memory / 1024 ** 3, 2)
        info.cudnn_version = str(torch.backends.cudnn.version())
    return info


def autocast_dtype(name: str, device: torch.device) -> torch.dtype | None:
    """Map a config string to an autocast dtype (``None`` disables autocast)."""
    key = (name or "fp32").lower()
    if key in {"fp32", "float32", "none", "off"}:
        return None
    if key in {"bf16", "bfloat16"}:
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 autocast requested on a GPU without bf16 support")
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"unknown precision: {name}")


@dataclass
class RunContext:
    """Bundle passed around by the engine."""

    device: torch.device
    seed: int = 2026
    precision: str = "fp32"
    strict_determinism: bool = False
    info: DeviceInfo = field(default_factory=lambda: DeviceInfo("cpu", "CPU"))

    @classmethod
    def create(cls, device: str = "auto", seed: int = 2026, precision: str = "fp32",
               strict_determinism: bool = False) -> "RunContext":
        resolved = resolve_device(device)
        seed_everything(seed)
        configure_determinism(strict_determinism)
        return cls(resolved, seed, precision, strict_determinism, describe_device(resolved))

    @property
    def amp_dtype(self) -> torch.dtype | None:
        return autocast_dtype(self.precision, self.device)

    def autocast(self):
        dtype = self.amp_dtype
        if dtype is None:
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
