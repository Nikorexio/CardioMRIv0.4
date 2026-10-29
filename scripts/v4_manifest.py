"""Build the single v0.4 split manifest ``data/v4_manifest.csv`` (PLAN.md, stage 0).

Rules (pre-registered in JOURNAL.md 2026-10-16 before this script was run):

* roles: ``cv`` (5-fold CV pool), ``test`` (frozen, opened once per pre-registered configuration),
  ``external`` (zero-shot with labels: Karim), ``external_unlabelled`` (EMIDEC challenge test 50),
  ``aux`` (cine sets without scar: detector / auxiliary myocardium, 5 folds), ``aux_test`` (ACDC testing 50),
  ``reserve_unlabelled`` (unlabelled challenge test images that are not used), ``excluded`` (failed QC).
* EMIDEC and MyoPS keep their v0.3.2 roles and folds (``outputs/reference_v032/cv_folds.json``), so the
  out-of-fold predictions of v0.4 and v1 are comparable patient by patient.
* CMR-MULTI LGE (labelled TR + VAL = 47): cases with ``qc_no_healthy_myo`` (the whole myocardium is labelled
  scar on every slice) are ``excluded``. From the rest, 10 go to ``test``, stratified by scar presence with
  largest-remainder quotas; the remainder is spread over the 5 folds, stratified by scar presence.
* Auxiliary sets are spread over the 5 folds stratified by their pathology group.
* One seed (2026) for every random draw; draws are made per dataset in a fixed order.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
N_FOLDS = 5
CMR_TEST_SIZE = 10


def quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder apportionment of ``total`` over strata of sizes ``counts``."""
    n = sum(counts.values())
    exact = {k: total * v / n for k, v in counts.items()}
    out = {k: math.floor(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def spread(ids: list[str], strata: list[str], rng: np.random.Generator) -> dict[str, int]:
    """Assign folds 0..4 per stratum: shuffle, then always give the next case to the fold that holds
    the fewest cases of this set so far (ties -> lowest fold index)."""
    folds: dict[str, int] = {}
    load = [0] * N_FOLDS
    for stratum in sorted(set(strata)):
        members = [i for i, s in zip(ids, strata) if s == stratum]
        members = [members[j] for j in rng.permutation(len(members))]
        for case in members:
            order = sorted(range(N_FOLDS), key=lambda f: (load[f], f))
            fold = order[0]
            folds[case] = fold
            load[fold] += 1
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", default=str(ROOT / "outputs/v4/inventory/inventory.csv"))
    parser.add_argument("--out", default=str(ROOT / "data/v4_manifest.csv"))
    args = parser.parse_args()
    inv = pd.read_csv(args.inventory, low_memory=False)
    ref = json.loads((ROOT / "outputs/reference_v032/cv_folds.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []

    def add(r, role, fold=None, note=""):
        has_scar = r.get("has_scar")
        rows.append({"dataset": r["dataset"], "case_id": r["case_id"], "role": role,
                     "fold": "" if fold is None else int(fold), "modality": r["modality"],
                     "group": r["group"], "source_split": r["source_split"],
                     "has_scar": "" if pd.isna(has_scar) else bool(has_scar),
                     "labelled": bool(r.get("labelled")), "note": note,
                     "image": r["image"], "label": "" if pd.isna(r.get("label")) else r["label"]})

    # EMIDEC / MyoPS: v0.3.2 folds
    fold_of: dict[str, int] = {}
    for k, fold in enumerate(ref["folds"]):
        for cid in fold["emidec"] + fold["myops"]:
            fold_of[cid] = k
    emidec_test = set(ref["emidec_test"])
    for _, r in inv[inv.dataset == "EMIDEC"].iterrows():
        if r.case_id in emidec_test:
            add(r, "test")
        else:
            add(r, "cv", fold_of[r.case_id])
    for _, r in inv[inv.dataset == "MyoPS"].iterrows():
        add(r, "cv", fold_of[r.case_id])

    # CMR-MULTI LGE
    cmr = inv[inv.dataset == "CMR-MULTI-LGE"]
    labelled = cmr[cmr.labelled.astype(bool)]
    for _, r in cmr[~cmr.labelled.astype(bool)].iterrows():
        add(r, "reserve_unlabelled")
    qc_fail = labelled[labelled.qc_no_healthy_myo.astype(str) == "True"]
    for _, r in qc_fail.iterrows():
        add(r, "excluded", note="qc_no_healthy_myo: whole myocardium labelled scar on every slice")
    ok = labelled.drop(qc_fail.index)
    strata = ok.has_scar.astype(str).map({"True": "scar", "False": "no_scar"})
    q = quotas(strata.value_counts().to_dict(), CMR_TEST_SIZE)
    test_ids: set[str] = set()
    for stratum in sorted(q):
        members = sorted(ok.case_id[strata == stratum])
        pick = rng.choice(len(members), size=q[stratum], replace=False)
        test_ids.update(members[i] for i in sorted(pick))
    pool = ok[~ok.case_id.isin(test_ids)]
    folds = spread(list(pool.case_id), list(strata[pool.index]), rng)
    for _, r in ok.iterrows():
        if r.case_id in test_ids:
            add(r, "test")
        else:
            add(r, "cv", folds[r.case_id])

    # external
    for _, r in inv[inv.dataset == "Karim"].iterrows():
        add(r, "external", note="" if r.get("scar_labelled") in (True, "True") else "myocardium only")
    for _, r in inv[inv.dataset == "EMIDEC-UNL"].iterrows():
        add(r, "external_unlabelled")

    # auxiliary cine sets
    acdc = inv[inv.dataset == "ACDC"]
    train = acdc[acdc.source_split == "training"]
    folds = spread(list(train.case_id), list(train.group), rng)
    for _, r in acdc.iterrows():
        add(r, "aux", folds[r.case_id]) if r.source_split == "training" else add(r, "aux_test")
    sb = inv[inv.dataset == "Sunnybrook"]
    folds = spread(list(sb.case_id), list(sb.group), rng)
    for _, r in sb.iterrows():
        add(r, "aux", folds[r.case_id])
    cine = inv[inv.dataset == "CMR-MULTI-CINE"]
    lab = cine[cine.labelled.astype(bool)]
    folds = spread(list(lab.case_id), ["all"] * len(lab), rng)
    for _, r in cine.iterrows():
        add(r, "aux", folds[r.case_id]) if r.case_id in folds else add(r, "reserve_unlabelled")

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)
    table = out.assign(has_scar=out.has_scar.astype(str)).pivot_table(
        index=["dataset", "role"], columns="has_scar", values="case_id", aggfunc="count", fill_value=0)
    print(table.to_string())
    cvlike = out[out.role.isin(["cv", "aux"])]
    print(cvlike.pivot_table(index="dataset", columns="fold", values="case_id", aggfunc="count").to_string())
    print("CMR-MULTI test:", sorted(test_ids), "quotas", q)


if __name__ == "__main__":
    main()
