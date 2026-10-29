"""The scar-presence rule must never become destructive.

A criterion may only be switched on when the data it is derived from separate
false components (normal patients) from true ones (pathological patients)
cleanly.  Without that gap, any threshold risks deleting real scars -- an
under-trained model in the CV smoke test produced a rule that would have removed
almost every true scar, which is what these tests pin down.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.postprocess import decide, margin_rule


def component(volume: float, slices: int) -> dict:
    return {"volume_mm3": volume, "slices": slices, "mean_prob": 0.9, "mean_unc": 0.1}


def patient(true_scar: bool, *components: dict) -> dict:
    return {"has_true_scar": true_scar, "components": list(components)}


def test_gap_on_both_criteria_uses_both():
    rule, evidence = margin_rule([patient(False, component(1196, 1)),
                                  patient(True, component(2288, 2))])
    assert rule["v_min_mm3"] == pytest.approx((1196 * 2288) ** 0.5)
    assert rule["min_slices"] == 2
    assert evidence["volume_gap_exists"] and evidence["slice_gap_exists"]


def test_no_volume_gap_disables_volume_criterion():
    rule, _ = margin_rule([patient(False, component(5000, 1)),
                           patient(True, component(2288, 2))])
    assert rule["v_min_mm3"] == 0.0
    assert rule["min_slices"] == 2


def test_no_gap_at_all_is_identity():
    rule, _ = margin_rule([patient(False, component(119841, 3)),
                           patient(True, component(2288, 2))])
    assert rule["v_min_mm3"] == 0.0 and rule["min_slices"] == 1


def test_no_false_components_is_identity():
    rule, _ = margin_rule([patient(False), patient(True, component(2288, 2))])
    assert rule["v_min_mm3"] == 0.0 and rule["min_slices"] == 1


@pytest.mark.parametrize("cases", [
    [patient(False, component(1196, 1)), patient(True, component(2288, 2))],
    [patient(False, component(5000, 1)), patient(True, component(2288, 2))],
    [patient(False, component(119841, 3)), patient(True, component(2288, 2))],
    [patient(False), patient(True, component(2288, 2))],
])
def test_rule_never_removes_a_true_scar_it_was_derived_from(cases):
    rule, _ = margin_rule(cases)
    for case in cases:
        if case["has_true_scar"]:
            assert decide(case, rule["v_min_mm3"], rule["gate"], rule["level"],
                          rule["min_slices"])


def test_decide_uses_largest_component():
    case = patient(False, component(100, 1), component(3000, 3))
    assert decide(case, v_min=1654, gate="none", level=0.0, min_slices=2)
    assert not decide(patient(False, component(100, 1)), 1654, "none", 0.0, 2)
