"""Invariants of the frozen v0.4 split manifest (data/v4_manifest.csv)."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "v4_manifest.csv"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built")


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(MANIFEST, keep_default_na=False)


def test_case_ids_unique(manifest):
    assert manifest.case_id.is_unique


def test_emidec_myops_keep_v032_folds(manifest):
    ref = json.loads((ROOT / "outputs/reference_v032/cv_folds.json").read_text(encoding="utf-8"))
    for k, fold in enumerate(ref["folds"]):
        for cid in fold["emidec"] + fold["myops"]:
            row = manifest[manifest.case_id == cid].iloc[0]
            assert row.role == "cv" and int(row.fold) == k
    test = set(manifest[(manifest.dataset == "EMIDEC") & (manifest.role == "test")].case_id)
    assert test == set(ref["emidec_test"])


def test_roles_and_folds(manifest):
    allowed = {"cv", "test", "external", "external_unlabelled", "aux", "aux_test",
               "reserve_unlabelled", "excluded"}
    assert set(manifest.role) <= allowed
    folded = manifest.role.isin(["cv", "aux"])
    assert manifest[folded].fold.astype(int).between(0, 4).all()
    assert (manifest[~folded].fold == "").all()


def test_cmr_multi_split(manifest):
    cmr = manifest[manifest.dataset == "CMR-MULTI-LGE"]
    test = cmr[cmr.role == "test"]
    assert len(test) == 10 and (test.has_scar == "True").sum() == 7
    assert set(cmr[cmr.role == "excluded"].case_id) == {"CMRM_LGE_SAX_010", "CMRM_LGE_SAX_012"}
    assert (cmr.role == "cv").sum() == 35


def test_external_never_in_training(manifest):
    assert set(manifest[manifest.dataset == "Karim"].role) == {"external"}
    assert set(manifest[manifest.dataset == "EMIDEC-UNL"].role) == {"external_unlabelled"}
