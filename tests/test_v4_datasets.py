"""v0.4 label encodings and the manifest loader."""
from pathlib import Path

import pytest
import torch

from cardiomri_gpu.datasets import blood_pool, decode_label, heart_region, manifest_records

ROOT = Path(__file__).resolve().parents[1]


def test_cmr_multi_lge_encoding():
    label = torch.tensor([0., 1., 2., 3., 4.])            # bg, LV cavity, myo, scar, RV
    myo, scar = decode_label(label, "CMR-MULTI-LGE")
    assert myo.tolist() == [False, False, True, True, False]
    assert scar.tolist() == [False, False, False, True, False]
    assert heart_region(label, "CMR-MULTI-LGE").tolist() == [False, True, True, True, False]
    assert blood_pool(label, "CMR-MULTI-LGE").tolist() == [False, True, False, False, False]


@pytest.mark.parametrize("dataset", ["ACDC", "Sunnybrook", "CMR-MULTI-CINE"])
def test_acdc_encoding(dataset):
    label = torch.tensor([0., 1., 2., 3.])                 # bg, RV, myo, LV cavity
    myo, scar = decode_label(label, dataset)
    assert myo.tolist() == [False, False, True, False] and not scar.any()
    assert heart_region(label, dataset).tolist() == [False, False, True, True]
    assert blood_pool(label, dataset).tolist() == [False, False, False, True]


def test_emidec_myops_unchanged():
    myo, scar = decode_label(torch.tensor([0., 1., 2., 3., 4.]), "EMIDEC")
    assert myo.tolist() == [False, False, True, True, True]
    assert scar.tolist() == [False, False, False, True, True]
    assert blood_pool(torch.tensor([500.]), "MyoPS").tolist() == [True]


@pytest.mark.skipif(not (ROOT / "data/v4_manifest.csv").exists(), reason="manifest not built")
def test_manifest_records_roles_and_scar():
    records = manifest_records(ROOT / "data/v4_manifest.csv", roles=("cv",))
    assert len(records) == 140
    assert sum(r.is_pathological for r in records) == 105
    assert {r.fold for r in records} == {0, 1, 2, 3, 4}
