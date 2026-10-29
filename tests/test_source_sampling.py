"""Source-sampling rules of the trainer (review block C)."""
from types import SimpleNamespace

import torch

from cardiomri_gpu.config import RunConfig
from cardiomri_gpu.determinism import RunContext
from cardiomri_gpu.engine import Trainer


def _trainer(rule: str) -> Trainer:
    config = RunConfig()
    config.train.source_sampling = rule
    return Trainer({}, config, RunContext.create("cpu"))


def _cache(emidec: int, myops: int):
    return SimpleNamespace(dataset_index=torch.tensor([0] * emidec + [1] * myops))


def test_permutation_keeps_old_rule():
    trainer = _trainer("permutation")
    trainer.set_source_sampling(_cache(8, 2))
    assert trainer.source_weights is None


def test_natural_is_uniform_over_slices():
    trainer = _trainer("natural")
    trainer.set_source_sampling(_cache(8, 2))
    assert torch.equal(trainer.source_weights, torch.ones(10, dtype=torch.float64))


def test_balanced_gives_each_dataset_half_of_the_draws():
    trainer = _trainer("balanced")
    trainer.set_source_sampling(_cache(8, 2))
    weights = trainer.source_weights
    assert torch.isclose(weights[:8].sum(), weights[8:].sum())
    generator = torch.Generator().manual_seed(0)
    draws = torch.multinomial(weights, 100_000, replacement=True, generator=generator)
    share = float((draws >= 8).double().mean())
    assert abs(share - 0.5) < 0.01


def test_single_dataset_balanced_equals_natural():
    trainer = _trainer("balanced")
    trainer.set_source_sampling(_cache(5, 0))
    weights = trainer.source_weights
    assert torch.allclose(weights / weights.sum(), torch.full((5,), 0.2, dtype=torch.float64))
