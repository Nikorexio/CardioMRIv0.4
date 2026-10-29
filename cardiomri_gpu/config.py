"""Typed configuration for a pipeline run.

Everything a run depends on lives in one dataclass tree so that the exact
configuration can be dumped next to the results.  YAML is optional -- the
loader falls back to a tiny built-in parser if PyYAML is not installed, which
keeps the "torch and numpy only" property of the package.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass
class DataConfig:
    emidec_root: str = r"${data_root}\emidec-dataset-1.0.1"     # ${key}: cardiomri_gpu.paths
    myops_root: str = r"${data_root}\MyoPS 2020 Dataset"
    split_manifest: str = "data/emidec_manifest_seed2026.csv"
    cache_dir: str = "outputs/cache"
    # 'fixed'  reproduces the archived CPU protocol (median train bbox, 64x64)
    # 'heart'  uses the ground-truth heart bbox for training and CropNet at inference
    roi_mode: str = "fixed"
    roi_size: int = 64
    full_size: int = 256
    crop_margin: int = 10
    percentile_low: float = 1.0
    percentile_high: float = 99.0
    slice_context: bool = True


@dataclass
class ModelConfig:
    channels: Sequence[int] = (8, 16, 32, 64)
    crop_channels: Sequence[int] = (8, 16, 32)
    cbam_reduction: int = 8
    num_classes: int = 3
    pde_steps: int = 0
    pde_eta: float = 5.0


@dataclass
class LossConfig:
    # cascade weights: dice, wce, boundary, dirichlet-KL, R_h
    fibroseg_weights: Sequence[float] = (0.5, 0.3, 0.2, 0.1, 0.01)
    # the archived CPU run used 0.55 CE + 0.45 Dice plus an evidence penalty
    legacy_dice_ce: bool = True
    evidence_penalty: float = 0.01
    # stage 7c: "full" (as before) or "misleading" (Sensoy et al. 2018); KL annealing epochs; expected log loss weight
    dirichlet_kl: str = "full"
    kl_anneal_epochs: int = 0
    expected_log_weight: float = 0.0
    # slice-level false-scar penalty (losses.false_scar_penalty); 0 = off
    fp_penalty: float = 0.0
    fp_topk: int = 32
    # which scar-free slices are penalised: "scar_free_slices" (all) or "normal_patients"
    fp_scope: str = "scar_free_slices"
    beta_kl: float = 1e-3
    lambda_mean: float = 1e-2
    lambda_scale: float = 1e-3
    eta: float = 5.0


@dataclass
class TrainConfig:
    epochs_crop: int = 0
    epochs_myo: int = 10
    epochs_scar: int = 22
    epochs_baseline: int = 16
    batch_size_myo: int = 64
    batch_size_scar: int = 48
    batch_size_baseline: int = 64
    lr_myo: float = 1.5e-3
    lr_scar: float = 1e-3
    lr_baseline: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    fused_optimizer: bool = True
    scheduler: str = "none"        # none | cosine
    warmup_epochs: int = 0
    grad_clip: float = 0.0
    augment: bool = False
    channels_last: bool = True
    compile_model: bool = False
    # online hard negative mining for ScarSegNet (Trainer.train_scar); 0 = off
    hnm_gamma: float = 0.0
    hnm_warmup: int = 50
    hnm_every: int = 10
    hnm_topk: int = 32
    # MyoSegNet: CE weight of ground-truth scar pixels (1 = the original loss)
    myo_scar_weight: float = 1.0
    # how slices of the two sources are presented (Trainer._run_stage):
    # "permutation" -- every slice once per epoch (the rule of every run before 2026-10-12);
    # "natural" -- the same number of draws per epoch, with replacement, uniform over slices;
    # "balanced" -- the same number of draws, with replacement, half from each dataset
    source_sampling: str = "permutation"
    train_controls: bool = True


@dataclass
class EvalConfig:
    threshold_grid_start: float = 0.05
    threshold_grid_stop: float = 0.95
    threshold_grid_step: float = 0.025
    bootstrap: int = 10_000
    evaluate_myops: bool = True


@dataclass
class RunConfig:
    name: str = "gpu_default"
    device: str = "auto"
    precision: str = "fp32"          # fp32 | bf16 | fp16
    seed: int = 2026
    strict_determinism: bool = False
    out_dir: str = "outputs/runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                              encoding="utf-8")


def _coerce(value: Any, target: Any) -> Any:
    if is_dataclass(target) and isinstance(value, dict):
        return _apply(target, value)
    return value


def _apply(instance: Any, updates: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(instance)}
    for key, value in updates.items():
        if key not in known:
            raise KeyError(f"unknown configuration key: {key}")
        current = getattr(instance, key)
        setattr(instance, key, _coerce(value, current))
    return instance


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal YAML subset: nested mappings, scalars and inline lists.

    Enough for the configs shipped here and removes PyYAML from the hard
    dependency list.
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, value = line.strip().partition(":")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        value = value.strip()
        if value == "":
            child: dict[str, Any] = {}
            parent[key.strip()] = child
            stack.append((indent, child))
            continue
        parent[key.strip()] = _parse_scalar(value)
    return root


def _parse_scalar(value: str) -> Any:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(v.strip()) for v in inner.split(",")]
    low = value.lower()
    if low in {"true", "yes"}:
        return True
    if low in {"false", "no"}:
        return False
    if low in {"null", "none", "~"}:
        return None
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            continue
    return value.strip("'\"")


def load_config(path: str | Path | None = None, **overrides: Any) -> RunConfig:
    """Load a YAML/JSON config and apply keyword overrides."""
    config = RunConfig()
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(text) or {}
        except ImportError:
            data = (json.loads(text) if str(path).endswith(".json")
                    else _parse_simple_yaml(text))
        _apply(config, data)
    if overrides:
        _apply(config, overrides)
    return config
