"""Stage 5f: honest out-of-fold evaluation of seed / architecture ensembles (EMIDEC + MyoPS pool).

Pre-registration: JOURNAL.md, "этап 5f — ансамбль на OOF; ПРЕДРЕГИСТРАЦИЯ".

Every member of the fold-k ensemble was trained on the 73 training patients of fold k only, so the mean of
their probabilities on the held-out patients of fold k is an out-of-fold prediction.

* ``ens3`` -- ``cv_nocmr_s{2026,2027,2028}`` (main);
* ``ens9`` -- ``ens3`` + ``cv_random_s*`` + ``cv_darts_s*`` (secondary).

Inference: ``describe_case(..., cascades=...)`` (``predict_cascade``, no TTA), ROI centre from detector v2 of
fold k, thresholds = mean of the members' validation thresholds (the v1_ens rule).  The L2 filter is fitted
again by outer leave-fold-out on the ensemble's components.

    python -I scripts/v4_ensemble_oof.py features --ensemble ens3
    python -I scripts/v4_ensemble_oof.py check
    python -I scripts/v4_ensemble_oof.py compare
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.aux_contrast import set_aux_contrast  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import manifest_records, set_pad_mode  # noqa: E402
from cardiomri_gpu.metrics import dice as mask_dice, hd95 as mask_hd95  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402
from v4_cv import LGE, MANIFEST, PAD_MODE, detector  # noqa: E402
from v4_scar_filter import load_fold, outer_keep  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "ensemble_oof"
SEEDS = (2026, 2027, 2028)
ENSEMBLES = {
    "ens1_check": ["cv_nocmr_s2026"],
    "ens3": [f"cv_nocmr_s{s}" for s in SEEDS],
    "ens9": [f"cv_{v}_s{s}" for v in ("nocmr", "random", "darts") for s in SEEDS],
    # 5f-b: v4_base (EMIDEC + MyoPS + CMR-MULTI), filter on all 140 OOF patients
    "base_ens3": [f"cv_base_s{s}" for s in SEEDS],
    # 7b: PDE ablation
    "pde0_ens3": [f"cv_pde0_s{s}" for s in SEEDS],
    "pdefix_ens3": [f"cv_pdefix_s{s}" for s in SEEDS],
    # 7c: evidential loss
    "edl_ens3": [f"cv_edl_s{s}" for s in SEEDS],
    # 9a: scar-weighted MyoSegNet
    "myow5_ens3": [f"cv_myow5_s{s}" for s in SEEDS],
    # 11b: MyoSegNet pre-trained on cine
    "pre_ens3": [f"cv_pre_s{s}" for s in SEEDS],
    # 11c: ScarSegNet loss variants (transmural ray loss, scar-boundary ignore band)
    "trans_ens3": [f"cv_trans_s{s}" for s in SEEDS],
    "band_ens3": [f"cv_band_s{s}" for s in SEEDS],
    # 11a: MyoPS C0 / T2 as extra input channels; aux_off_ens3 = the same models with the channels zeroed at inference
    "aux_ens3": [f"cv_aux_s{s}" for s in SEEDS],
    "aux_off_ens3": [f"cv_aux_s{s}" for s in SEEDS],
    # 11e: Dirichlet with a soft scar-contour target (7c evidential objective, sigma = 1 px)
    "dsoft_ens3": [f"cv_dsoft_s{s}" for s in SEEDS],
}
# 11h-2: single models of the label-noise study (masks / AHA per run): single_<run>
ENSEMBLES.update({f"single_{run}": [run] for run in
                  [f"cv_{v}_s{s}" for v in ("nocmr", "edl", "ls2", "ls2edl", "ls4", "ls4edl", "lg", "lgedl")
                   for s in SEEDS]})
POOL_OF = {"base_ens3": ("EMIDEC", "MyoPS", "CMR-MULTI-LGE")}


def setup(device: str):
    set_pad_mode(PAD_MODE)
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": "freq", "myo_mode": "myosegnet"}
    return config, geometry, torch.device(device)


def configure_aux(ensemble: str) -> None:
    """Stage 11a: aux-contrast switch from the members' identity (all members must agree)."""
    flags = {bool(json.loads((V4 / run / "identity.json").read_text(encoding="utf-8")).get("aux_contrast"))
             for run in ENSEMBLES[ensemble]}
    assert len(flags) == 1, f"{ensemble}: members disagree on aux_contrast"
    set_aux_contrast(flags.pop(), inference_off=ensemble.startswith("aux_off"))


def command_features(args) -> None:
    config, geometry, device = setup(args.device)
    configure_aux(args.ensemble)
    members = ENSEMBLES[args.ensemble]
    pool = list(POOL_OF.get(args.ensemble, ("EMIDEC", "MyoPS")))
    for run in members:
        identity = json.loads((V4 / run / "identity.json").read_text(encoding="utf-8"))
        assert identity.get("train_pool", identity["pool"]) == pool and "coupling" not in identity, run
        assert "pseudo" not in identity and "hnm_gamma" not in identity, run
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    out = OUT / args.ensemble
    out.mkdir(parents=True, exist_ok=True)
    folds = [int(f) for f in args.folds.split(",")] if args.folds else list(range(5))
    patients, components, used = [], [], {}
    started = time.perf_counter()
    for fold in folds:
        splits = [json.loads((V4 / run / f"fold_{fold}" / "split.json").read_text("utf-8")) for run in members]
        assert all(s == splits[0] for s in splits), "members disagree on the fold split"
        cascades = []
        for run in members:
            nets = load_fold(V4 / run, fold, config, device)
            cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
        thresholds = [json.loads((V4 / run / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
                      for run in members]
        mean = {k: float(np.mean([t[k] for t in thresholds])) for k in ("myo", "scar")}
        used[str(fold)] = mean
        crop = {"crop": detector(fold, config, device)}
        for case_id in splits[0]["heldout"]:
            with torch.no_grad():
                patient, rows, masks = describe_case(index[case_id], crop, mean, geometry, device,
                                                     cascades=cascades, return_masks=True)
            scar = masks["labels"] > 0
            as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
            spacing = tuple(float(s) for s in masks["spacing"])
            gt = masks["gt_scar"]
            patients.append({**patient, "fold": fold,
                             "dice_scar": mask_dice(as_t(scar), as_t(gt)),
                             "hd95_scar": (mask_hd95(as_t(scar), as_t(gt), spacing)
                                           if gt.any() and scar.any() else float("nan")),
                             "scar_pred_nonempty": bool(scar.any())})
            components.extend({**row, "fold": fold} for row in rows)
        del cascades
        torch.cuda.empty_cache()
        print(f"{args.ensemble} fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    pd.DataFrame(patients).to_csv(out / "patients_oof.csv", index=False)
    pd.DataFrame(components).to_csv(out / "components_oof.csv", index=False)
    atomic_write_json({"members": members, "thresholds": used}, out / "members.json")


def command_check(args) -> None:
    """ens1_check (one member through the ensemble path) against the scored CV run."""
    ours = pd.read_csv(OUT / "ens1_check" / "patients_oof.csv").set_index("case_id")
    ref = pd.read_csv(V4 / "cv_nocmr_s2026" / "oof_scores.csv").set_index("case_id").loc[ours.index]
    result = {f"max_abs_{m}": float(np.abs(ours[m] - ref[m]).max()) for m in ("dice_myo", "dice_scar")}
    result["n"] = int(len(ours))
    result["worst_scar"] = (ours.dice_scar - ref.dice_scar).abs().sort_values().tail(3).round(4).to_dict()
    atomic_write_json(result, OUT / "check.json")
    print(json.dumps(result, indent=2))


def bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 2026) -> list[float]:
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def ensemble_table(name: str) -> pd.DataFrame:
    """Per patient: raw scar / myo metrics and the scar Dice after the refitted L2 filter."""
    sc.COLUMNS = list(FEATURES)
    patients = pd.read_csv(OUT / name / "patients_oof.csv")
    comps = pd.read_csv(OUT / name / "components_oof.csv")
    em_p = patients[patients.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    em_c = comps[comps.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    keep, choices = outer_keep(em_c, em_p, "l2_A")
    em_p["dice_l2"] = patient_dice(em_c, em_p, keep)
    raw_check = patient_dice(em_c, em_p, np.ones(len(em_c), bool))
    assert np.abs(raw_check - em_p.dice_scar.to_numpy()).max() < 1e-6
    # CMR-MULTI held-out cases (never trained on): filter fitted on all EMIDEC + MyoPS components
    cmr_p = patients[patients.dataset == "CMR-MULTI-LGE"].reset_index(drop=True)
    cmr_c = comps[comps.dataset == "CMR-MULTI-LGE"].reset_index(drop=True)
    choice, _ = sc.select("l2_A", em_c, em_p)
    cmr_keep = (sc.fit_predict("l2", em_c, cmr_c, choice["C"]) >= choice["t"]
                if len(cmr_c) else np.zeros(0, bool))
    cmr_p["dice_l2"] = patient_dice(cmr_c, cmr_p, cmr_keep)
    frame = pd.concat([em_p, cmr_p], ignore_index=True)
    frame["lost"] = frame.has_true_scar & (frame.dice_l2 < 1e-6)
    frame["fp_l2"] = ~frame.has_true_scar & (frame.dice_l2 < 0.5)
    return frame[["dataset", "case_id", "has_true_scar", "dice_myo", "hd95_myo", "dice_scar", "hd95_scar",
                  "scar_pred_nonempty", "dice_l2", "lost", "fp_l2"]]


def single_table() -> pd.DataFrame:
    """nocmr single models, per patient mean over the three seeds (as every stage-5 comparison)."""
    raw = pd.concat([pd.read_csv(V4 / f"cv_nocmr_s{s}" / "oof_scores.csv") for s in SEEDS])
    raw = raw.assign(has_true_scar=raw.case_group == "pathological")
    raw = raw.groupby(["dataset", "case_id", "has_true_scar"])[
        ["dice_myo", "hd95_myo", "dice_scar", "hd95_scar", "scar_pred_nonempty"]].mean().reset_index()
    fil = pd.read_csv(V4 / "scar_filter" / "nocmr_patient_dice.csv")
    fil = fil[fil.method == "nocmr+l2_A"].assign(lost=lambda d: d.has_true_scar.astype(bool) & (d.dice < 1e-6),
                                                 fp_l2=lambda d: ~d.has_true_scar.astype(bool) & (d.dice < 0.5))
    fil = fil.groupby("case_id")[["dice", "lost", "fp_l2"]].mean().rename(columns={"dice": "dice_l2"})
    return raw.merge(fil, left_on="case_id", right_index=True, how="left")


def summary(frame: pd.DataFrame) -> dict:
    path, norm = frame[frame.has_true_scar], frame[~frame.has_true_scar]
    return {"n": int(len(frame)), "dice_myo": round(frame.dice_myo.mean(), 4),
            "hd95_myo": round(frame.hd95_myo.replace(np.inf, np.nan).mean(), 2),
            "dice_scar_path_raw": round(path.dice_scar.mean(), 4),
            "hd95_scar_path_raw": round(path.hd95_scar.replace(np.inf, np.nan).mean(), 2),
            "fp_rate_normals_raw": round(norm.scar_pred_nonempty.mean(), 4),
            "dice_scar_all_l2": round(frame.dice_l2.mean(), 4),
            "dice_scar_path_l2": round(path.dice_l2.mean(), 4),
            "dice_normals_l2": round(norm.dice_l2.mean(), 4),
            "lost_pathological_l2": round(float(path.lost.sum()), 2),
            "fp_normals_l2": round(float(norm.fp_l2.sum()), 2)}


def paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    m = a.merge(b, on=["dataset", "case_id", "has_true_scar"], suffixes=("_a", "_b"))
    path = m.has_true_scar.astype(bool)
    return {"n": int(len(m)),
            "dice_scar_path_raw": bootstrap((m.dice_scar_a - m.dice_scar_b)[path]),
            "dice_scar_all_l2": bootstrap(m.dice_l2_a - m.dice_l2_b),
            "dice_myo": bootstrap(m.dice_myo_a - m.dice_myo_b),
            "fp_rate_normals_raw": bootstrap((m.scar_pred_nonempty_a.astype(float)
                                              - m.scar_pred_nonempty_b.astype(float))[~path])}


def command_compare(args) -> None:
    tables = {"nocmr": single_table(), **{n: ensemble_table(n) for n in ("ens3", "ens9")}}
    result = {"means": {}, "paired": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]),
                             ("MyoPS", ["MyoPS"]), ("CMR-MULTI-LGE", ["CMR-MULTI-LGE"])):
        sub = {n: t[t.dataset.isin(datasets)] for n, t in tables.items()}
        if cohort == "CMR-MULTI-LGE":
            sub.pop("nocmr")       # single-model CMR-MULTI filter numbers come from another fit
        result["means"][cohort] = {n: summary(t) for n, t in sub.items()}
        for n in ("ens3", "ens9"):
            if "nocmr" in sub:
                result["paired"][f"{cohort}: {n}-nocmr"] = paired(sub[n], sub["nocmr"])
        result["paired"][f"{cohort}: ens9-ens3"] = paired(sub["ens9"], sub["ens3"])
    assert result["paired"]["EMIDEC+MyoPS: ens3-nocmr"]["n"] == 105
    atomic_write_json(result, OUT / "summary.json")
    print(json.dumps(result, indent=1, ensure_ascii=False))


def command_compare_pair(args) -> None:
    """``--ensemble`` against ``--against`` (default ens3): paired OOF differences per cohort."""
    a, b = ensemble_table(args.ensemble), ensemble_table(args.against)
    result = {"means": {}, "paired": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]), ("MyoPS", ["MyoPS"]),
                             ("CMR-MULTI-LGE", ["CMR-MULTI-LGE"])):
        sa, sb = a[a.dataset.isin(datasets)], b[b.dataset.isin(datasets)]
        if not len(sa):
            continue
        result["means"][cohort] = {args.ensemble: summary(sa), args.against: summary(sb)}
        result["paired"][f"{cohort}: {args.ensemble}-{args.against}"] = paired(sa, sb)
    assert result["paired"][f"EMIDEC+MyoPS: {args.ensemble}-{args.against}"]["n"] == 105
    atomic_write_json(result, OUT / f"summary_{args.ensemble}_vs_{args.against}.json")
    print(json.dumps(result, indent=1, ensure_ascii=False))


def base_ensemble_table() -> pd.DataFrame:
    """base_ens3 per patient; the L2 filter by outer leave-fold-out on all 140 patients (as stage 4)."""
    sc.COLUMNS = list(FEATURES)
    patients = pd.read_csv(OUT / "base_ens3" / "patients_oof.csv")
    comps = pd.read_csv(OUT / "base_ens3" / "components_oof.csv")
    assert len(patients) == 140
    keep, _ = outer_keep(comps, patients, "l2_A")
    patients["dice_l2"] = patient_dice(comps, patients, keep)
    assert np.abs(patient_dice(comps, patients, np.ones(len(comps), bool))
                  - patients.dice_scar.to_numpy()).max() < 1e-6
    patients["lost"] = patients.has_true_scar & (patients.dice_l2 < 1e-6)
    patients["fp_l2"] = ~patients.has_true_scar & (patients.dice_l2 < 0.5)
    return patients[["dataset", "case_id", "has_true_scar", "dice_myo", "hd95_myo", "dice_scar", "hd95_scar",
                     "scar_pred_nonempty", "dice_l2", "lost", "fp_l2"]]


def base_single_table() -> pd.DataFrame:
    """v4_base single models (stage 3/4), per patient mean over the three seeds; filter base+l2_A."""
    raw = pd.concat([pd.read_csv(V4 / f"cv_base_s{s}" / "oof_scores.csv") for s in SEEDS])
    raw = raw.assign(has_true_scar=raw.case_group == "pathological")
    raw = raw.groupby(["dataset", "case_id", "has_true_scar"])[
        ["dice_myo", "hd95_myo", "dice_scar", "hd95_scar", "scar_pred_nonempty"]].mean().reset_index()
    fil = pd.read_csv(V4 / "scar_filter" / "oof_patient_dice.csv")
    fil = fil[fil.method == "base+l2_A"].assign(lost=lambda d: d.has_true_scar.astype(bool) & (d.dice < 1e-6),
                                                fp_l2=lambda d: ~d.has_true_scar.astype(bool) & (d.dice < 0.5))
    fil = fil.groupby("case_id")[["dice", "lost", "fp_l2"]].mean().rename(columns={"dice": "dice_l2"})
    return raw.merge(fil, left_on="case_id", right_index=True, how="left")


def command_compare_base(args) -> None:
    tables = {"base": base_single_table(), "base_ens3": base_ensemble_table(), "ens3": ensemble_table("ens3")}
    result = {"means": {}, "paired": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]),
                             ("MyoPS", ["MyoPS"]), ("CMR-MULTI-LGE", ["CMR-MULTI-LGE"])):
        sub = {n: t[t.dataset.isin(datasets)] for n, t in tables.items()}
        result["means"][cohort] = {n: summary(t) for n, t in sub.items()}
        for ref in ("base", "ens3"):
            result["paired"][f"{cohort}: base_ens3-{ref}"] = paired(sub["base_ens3"], sub[ref])
    assert result["paired"]["EMIDEC+MyoPS: base_ens3-ens3"]["n"] == 105
    assert result["paired"]["CMR-MULTI-LGE: base_ens3-ens3"]["n"] == 35
    em = result["paired"]["EMIDEC+MyoPS: base_ens3-ens3"]
    cmr = result["paired"]["CMR-MULTI-LGE: base_ens3-ens3"]
    result["rule"] = {"non_inferior_scar_path_raw": em["dice_scar_path_raw"][1] > -0.02,
                      "non_inferior_scar_all_l2": em["dice_scar_all_l2"][1] > -0.02,
                      "cmr_myo_gain": cmr["dice_myo"][1] > 0}
    result["rule"]["combines"] = all(result["rule"].values())
    atomic_write_json(result, OUT / "summary_base.json")
    print(json.dumps(result, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("features", "check", "compare", "compare-base", "compare-pair"))
    parser.add_argument("--ensemble", default="ens3", choices=tuple(ENSEMBLES))
    parser.add_argument("--against", default="ens3", choices=tuple(ENSEMBLES))
    parser.add_argument("--folds", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"features": command_features, "check": command_check, "compare": command_compare,
     "compare-base": command_compare_base, "compare-pair": command_compare_pair}[args.command](args)


if __name__ == "__main__":
    main()
