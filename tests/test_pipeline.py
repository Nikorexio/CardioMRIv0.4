"""Data pipeline and engine.

The dataset tests are the ones that guarantee the CPU/GPU comparison is about
the device: they assert that the GPU preprocessing reproduces the archived CPU
protocol exactly (same fixed ROI, same slice counts, same class weights).
They are skipped automatically when EMIDEC is not present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu import paths
from cardiomri_gpu.config import RunConfig, load_config
from cardiomri_gpu.datasets import (build_slice_cache, class_weights_from, decode_label,
                                    derive_fixed_roi, emidec_records, fixed_box,
                                    myops_records, percentile_scale)
from cardiomri_gpu.determinism import RunContext, seed_everything
from cardiomri_gpu.engine import Trainer, batch_indices
from cardiomri_gpu.inference import tune_thresholds
from cardiomri_gpu.models import build_models

ROOT = Path(__file__).resolve().parents[1]
EMIDEC = paths.get("data_root") / "emidec-dataset-1.0.1"
MYOPS = paths.get("data_root") / "MyoPS 2020 Dataset"
MANIFEST = ROOT / "data" / "emidec_manifest_seed2026.csv"

# Values produced by the archived CPU run (A_D_CPU_reproduction_20260903).
ARCHIVED_ROI = [0.421875, 0.421875, 0.6015625, 0.609375]
ARCHIVED_CLASS_WEIGHTS = [0.15903453528881073, 0.43530216813087463, 2.405663251876831]
ARCHIVED_SLICES = {"train": 498, "val": 70, "test": 140}

needs_emidec = pytest.mark.skipif(not EMIDEC.is_dir(), reason="EMIDEC dataset not available")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def records():
    return emidec_records(EMIDEC, MANIFEST)


@needs_emidec
def test_split_matches_archive(records):
    counts: dict[str, int] = {}
    for record in records:
        counts[record.split] = counts.get(record.split, 0) + 1
    assert counts == {"train": 70, "val": 10, "test": 20}


@needs_emidec
def test_fixed_roi_reproduces_archive(records):
    train = [r for r in records if r.split == "train"]
    roi = derive_fixed_roi(train, 64, DEVICE)
    assert np.allclose(roi, ARCHIVED_ROI, atol=1e-9)


@needs_emidec
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_slice_counts_match_archive(records, split):
    subset = [r for r in records if r.split == split]
    cache = build_slice_cache(subset, ARCHIVED_ROI, 64, DEVICE)
    assert len(cache) == ARCHIVED_SLICES[split]


@needs_emidec
def test_class_weights_match_archive(records):
    train = [r for r in records if r.split == "train"]
    cache = build_slice_cache(train, ARCHIVED_ROI, 64, DEVICE)
    weights = [float(w) for w in class_weights_from(cache)]
    assert np.allclose(weights, ARCHIVED_CLASS_WEIGHTS, atol=1e-6)


@needs_emidec
def test_myops_cases_present():
    if not MYOPS.is_dir():
        pytest.skip("MyoPS dataset not available")
    assert len(myops_records(MYOPS)) == 25


def test_percentile_scale_matches_numpy():
    generator = torch.Generator().manual_seed(0)
    volume = torch.rand((5, 24, 24), generator=generator) * 500 - 100
    expected = []
    for one in volume.numpy():
        low, high = np.percentile(one.ravel(), [1.0, 99.0])
        expected.append(np.clip((one - low) / (high - low), 0.0, 1.0))
    got = percentile_scale(volume.to(DEVICE)).cpu().numpy()
    assert np.allclose(np.stack(expected), got, atol=1e-5)


def test_percentile_scale_handles_constant_slice():
    volume = torch.zeros((2, 8, 8))
    volume[1] = 3.0
    scaled = percentile_scale(volume.to(DEVICE)).cpu()
    assert float(scaled.abs().max()) == 0.0


def test_fixed_box_clamping():
    assert fixed_box((10, 10), [0.0, 0.0, 1.0, 1.0]) == (0, 0, 10, 10)
    # degenerate request must still yield a box at least two pixels wide
    box = fixed_box((10, 10), [0.9, 0.9, 0.91, 0.91])
    assert box[2] - box[0] >= 2 and box[3] - box[1] >= 2


def test_label_decoding():
    label = torch.tensor([[0, 1, 2], [3, 4, 2]], dtype=torch.float32)
    myocardium, scar = decode_label(label, "EMIDEC")
    assert myocardium.sum() == 4 and scar.sum() == 2
    myops = torch.tensor([[0, 200, 1220], [2221, 500, 200]], dtype=torch.float32)
    myocardium, scar = decode_label(myops, "MyoPS")
    assert myocardium.sum() == 4 and scar.sum() == 1


def test_batch_order_is_device_independent():
    """The comparison is only fair if both devices see the same batches."""
    generator_cpu = torch.Generator().manual_seed(2026)
    generator_gpu = torch.Generator().manual_seed(2026)
    on_cpu = batch_indices(100, 32, True, generator_cpu, torch.device("cpu"))
    on_other = batch_indices(100, 32, True, generator_gpu, torch.device(DEVICE))
    for a, b in zip(on_cpu, on_other):
        assert torch.equal(a, b.cpu())


def test_config_roundtrip(tmp_path):
    config = load_config(ROOT / "configs" / "parity_fixedroi.yaml")
    assert config.data.roi_size == 64
    assert config.train.epochs_scar == 22
    assert tuple(config.model.channels) == (8, 16, 32, 64)
    path = tmp_path / "config.json"
    config.dump(path)
    assert path.exists()


def test_trainer_runs_one_epoch():
    """Engine smoke test on synthetic data -- no dataset required."""
    seed_everything(2026)
    config = RunConfig()
    config.train.epochs_myo = 1
    config.train.epochs_scar = 1
    config.train.epochs_baseline = 0
    config.train.batch_size_myo = 8
    config.train.batch_size_scar = 8
    config.train.train_controls = False
    config.model.channels = (4, 8, 16)
    context = RunContext.create(DEVICE, 2026, "fp32", False)

    from cardiomri_gpu.datasets import SliceCache

    count = 16
    cache = SliceCache(
        roi_image=torch.rand((count, 1, 32, 32), device=context.device),
        context=torch.rand((count, 3, 32, 32), device=context.device),
        target=torch.randint(0, 3, (count, 32, 32), device=context.device),
        roi_spacing=torch.ones((count, 2), device=context.device),
        case_index=torch.zeros(count, dtype=torch.long, device=context.device),
        case_ids=["Case_P001"],
    )
    models = build_models(config.model.channels, 4, 3, 0, (4, 8))
    trainer = Trainer(models, config, context, class_weights_from(cache))
    results = trainer.fit(cache)
    assert len(results["myo"].history) == 1
    assert np.isfinite(results["scar"].history[0])


def test_threshold_tuning_prefers_pathological_patients():
    """Normal patients must not be able to win the scar threshold by being empty."""
    device = torch.device(DEVICE)
    count = 4
    target = torch.zeros((count, 8, 8), dtype=torch.long, device=device)
    target[0, :4] = 2          # pathological patient with scar
    case_index = torch.tensor([0, 0, 1, 1], device=device)
    case_ids = ["Case_P001", "Case_N002"]
    scar_probability = torch.zeros((count, 8, 8), device=device)
    scar_probability[0, :4] = 0.8
    scar_probability[2] = 0.3   # false positives on the normal patient
    myo_probability = (target > 0).float()
    out = tune_thresholds({"m": (myo_probability, scar_probability)}, target,
                          case_index, case_ids)
    assert 0.3 < out["m"]["scar"] <= 0.8
    assert out["m"]["val_normal_scar_fp_case_fraction"] == 0.0
