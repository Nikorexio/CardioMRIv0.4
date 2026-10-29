"""Stage 5c: threshold choice from per-patient counts = ``tune_thresholds``; inner parts are disjoint."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.inference import tune_thresholds  # noqa: E402
from v4_nested_thresholds import inner_parts, select_thresholds  # noqa: E402


def counts_frame(myo, scar, target, case_index, case_ids, grid):
    rows = []
    for patient, case_id in enumerate(case_ids):
        sel = case_index == patient
        for name, prob, truth in (("myo", myo[sel], target[sel] > 0), ("scar", scar[sel], target[sel] >= 2)):
            for i, t in enumerate(grid):
                predicted = prob >= t
                rows.append({"case_id": case_id, "t_index": i, "name": name,
                             "inter": int((predicted & truth).sum()), "pred": int(predicted.sum()),
                             "gt": int(truth.sum())})
    frame = pd.DataFrame(rows).pivot_table(index=["case_id", "t_index"], columns="name",
                                           values=["inter", "pred", "gt"])
    frame.columns = [f"{name}_{kind}" for kind, name in frame.columns]
    return frame.reset_index()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_select_matches_tune_thresholds(seed):
    generator = torch.Generator().manual_seed(seed)
    case_ids = ["Case_P001", "Case_P002", "Case_P003", "Case_N004", "Case_N005", "MyoPS_101"]
    n = 300
    case_index = torch.arange(len(case_ids)).repeat_interleave(n)
    target = torch.randint(0, 3, (len(case_ids) * n,), generator=generator)
    target[case_index == 3] = target[case_index == 3].clamp_max(1)      # normals: no scar
    target[case_index == 4] = target[case_index == 4].clamp_max(1)
    noise = torch.rand(target.shape, generator=generator)
    myo = (0.6 * (target > 0).float() + 0.4 * noise).clamp(0, 1)
    scar = (0.5 * (target >= 2).float() + 0.5 * torch.rand(target.shape, generator=generator)).clamp(0, 1)
    expected = tune_thresholds({"F": (myo, scar)}, target, case_index, case_ids)["F"]
    grid = torch.arange(0.05, 0.95 + 1e-9, 0.025, dtype=torch.float32)
    got = select_thresholds(counts_frame(myo, scar, target, case_index, case_ids, grid), grid.numpy())
    assert got["myo"] == pytest.approx(expected["myo"])
    assert got["scar"] == pytest.approx(expected["scar"])
    assert got["inner_patient_dice_scar_pathological"] == pytest.approx(
        expected["val_patient_dice_scar_pathological"], abs=1e-6)
    assert got["n_inner_pathological"] == 3 and got["n_inner_normal"] == 2


def test_inner_parts_disjoint_and_stratified():
    records = [SimpleNamespace(case_id=f"Case_{'P' if i % 3 else 'N'}{i:03d}", dataset="EMIDEC",
                               is_pathological=bool(i % 3)) for i in range(67)]
    records += [SimpleNamespace(case_id=f"MyoPS_{i}", dataset="MyoPS", is_pathological=True)
                for i in range(17)]
    parts = inner_parts(records, fold=2, split_seed=2026)
    flat = [c for p in parts for c in p]
    assert len(flat) == len(set(flat)) == 84
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    myops = [sum(c.startswith("MyoPS") for c in p) for p in parts]
    assert max(myops) - min(myops) <= 1
    assert parts == inner_parts(records, fold=2, split_seed=2026)
    assert parts != inner_parts(records, fold=3, split_seed=2026)
