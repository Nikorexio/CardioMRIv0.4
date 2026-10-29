"""Interrupt / resume.

The property that matters: a run stopped at an arbitrary epoch and resumed ends
with *exactly* the same weights as a run that was never stopped.  Checked on
the CPU with strict determinism, where "exactly" means bit for bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.checkpoint import (AsyncWriter, StageCheckpointer, StopController,
                                      StopRequested, atomic_save)
from cardiomri_gpu.config import RunConfig
from cardiomri_gpu.datasets import SliceCache, class_weights_from
from cardiomri_gpu.determinism import RunContext, seed_everything
from cardiomri_gpu.engine import Trainer
from cardiomri_gpu.models import build_models


class StopAfter(StopController):
    """Requests a stop once ``n`` epoch boundaries have been seen."""

    def __init__(self, n: int) -> None:
        super().__init__(None)
        self.n = n
        self.calls = 0

    def requested(self) -> bool:
        self.calls += 1
        return self.calls >= self.n


def _setup(epochs: int = 6, augment: bool = True):
    config = RunConfig()
    config.train.epochs_myo = epochs
    config.train.batch_size_myo = 4
    config.train.augment = augment
    config.train.scheduler = "cosine"
    config.train.fused_optimizer = False
    config.model.channels = (4, 8, 16)
    context = RunContext.create("cpu", 2026, "fp32", strict_determinism=True)
    seed_everything(2026)
    generator = torch.Generator().manual_seed(0)
    count = 12
    cache = SliceCache(
        roi_image=torch.rand((count, 1, 32, 32), generator=generator),
        context=torch.rand((count, 3, 32, 32), generator=generator),
        target=torch.randint(0, 3, (count, 32, 32), generator=generator),
        roi_spacing=torch.ones((count, 2)),
        case_index=torch.zeros(count, dtype=torch.long),
        case_ids=["Case_P001"],
    )
    seed_everything(2026)
    models = build_models(config.model.channels, 4, 3, 0, (4, 8))
    return config, context, cache, models


def _factory(directory: Path, stop: StopController):
    writer = AsyncWriter()
    return lambda stage: StageCheckpointer(directory, stage, stop, writer,
                                           interval_seconds=1e9)


def test_resume_is_bit_identical(tmp_path):
    config, context, cache, models = _setup()
    reference = Trainer(models, config, context, class_weights_from(cache))
    reference.train_myocardium(cache)
    expected = {k: v.clone() for k, v in models["myo"].state_dict().items()}

    # stop after 2 epochs, then after 2 more, then finish
    for stop_after in (2, 2, 10 ** 9):
        config, context, cache, models = _setup()
        trainer = Trainer(models, config, context, class_weights_from(cache),
                          checkpoints=_factory(tmp_path, StopAfter(stop_after)))
        try:
            trainer.train_myocardium(cache)
        except StopRequested:
            continue
    resumed = models["myo"].state_dict()
    for key, value in expected.items():
        assert torch.equal(value, resumed[key]), f"weights differ after resume: {key}"


def test_finished_stage_is_skipped(tmp_path):
    config, context, cache, models = _setup(epochs=2)
    Trainer(models, config, context, class_weights_from(cache),
            checkpoints=_factory(tmp_path, StopAfter(10 ** 9))).train_myocardium(cache)
    assert (tmp_path / "myo.final.pt").exists()
    assert not (tmp_path / "myo.progress.pt").exists()
    weights = {k: v.clone() for k, v in models["myo"].state_dict().items()}

    config, context, cache, fresh = _setup(epochs=2)
    result = Trainer(fresh, config, context, class_weights_from(cache),
                     checkpoints=_factory(tmp_path, StopAfter(10 ** 9))).train_myocardium(cache)
    assert len(result.history) == 2
    for key, value in weights.items():
        assert torch.equal(value, fresh["myo"].state_dict()[key])


def test_stop_file_requests_stop(tmp_path):
    stop_file = tmp_path / "STOP"
    controller = StopController(stop_file)
    assert not controller.requested()
    stop_file.write_text("")
    assert controller.requested()


def test_atomic_save_leaves_no_temporary(tmp_path):
    target = tmp_path / "state.pt"
    atomic_save({"x": torch.arange(3)}, target)
    assert target.exists()
    assert not (tmp_path / "state.pt.tmp").exists()
    assert torch.equal(torch.load(target)["x"], torch.arange(3))
