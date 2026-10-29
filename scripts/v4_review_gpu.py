"""GPU checks A and B prompted by the external review (``REVIEW.md``).

Pre-registration: JOURNAL.md, "ревью, GPU-проверки A и B; ПРЕДРЕГИСТРАЦИЯ до запуска".

``thresholds``   A: validation scar thresholds of the 15 ``cv_nocmr_s*`` cascades re-chosen with pathological / normal from
                 the manifest ``has_scar`` (rule of ``inference.tune_thresholds`` unchanged; the ids are renamed to
                 ``Case_P`` / ``Case_N`` before the call) against the prefix rule, then OOF ens3 (5f path) and L2 (A)
                 leave-fold-out for both arms; A2: single ``cv_nocmr_s2026`` with the 5c nested thresholds, prefix
                 against ``has_scar`` (``review_checks/thresholds.json``).
``calibration``  B: isotonic p_scar map of 7a fitted on the 84 inner out-of-fold patients of fold k (inner cascades of
                 5c, ``cv_nested_s2026``) against the map fitted on the 11 validation patients of the outer model;
                 both applied to the held-out patients of fold k predicted by ``cv_nocmr_s2026/fold_k``.

Output: ``outputs/v4/review_checks/{gpu_thresholds, gpu_calibration}/``.  Test sets are not touched.  Each phase writes
its file and is skipped when the file exists (Ctrl+C, then the same command resumes).

    python -I scripts/v4_review_gpu.py thresholds
    python -I scripts/v4_review_gpu.py calibration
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

import v4_ensemble_oof as eo  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import manifest_records  # noqa: E402
from cardiomri_gpu.inference import tune_thresholds, validation_probabilities_physical  # noqa: E402
from cardiomri_gpu.metrics import dice as mask_dice, hd95 as mask_hd95  # noqa: E402
from cardiomri_gpu.scar_classifier import describe_case  # noqa: E402
from v4_cv import LGE, MANIFEST, ROI_RULE, detector  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "review_checks"
SEEDS = (2026, 2027, 2028)
ARMS = ("prefix", "has_scar")


def flags() -> dict:
    manifest = pd.read_csv(MANIFEST)
    return {r.case_id: bool(r.has_scar) for r in manifest.itertuples() if r.role == "cv"}


# --------------------------------------------------------------------------- A: thresholds
def validation_thresholds(config, geometry, device, index, has_scar: dict) -> dict:
    """{run: {fold: {arm: {myo, scar, ...}}}} on the inner validation of every cascade."""
    out = {}
    for seed in SEEDS:
        run = f"cv_nocmr_s{seed}"
        out[run] = {}
        for fold in range(5):
            split = json.loads((V4 / run / f"fold_{fold}" / "split.json").read_text("utf-8"))
            nets = load_fold(V4 / run, fold, config, device)
            models = {"myo": nets["myo"], "scar": nets["scar"], "crop": detector(fold, config, device)}
            records = [index[c] for c in split["val"]]
            with torch.no_grad():
                probabilities, target, case_index, case_ids = validation_probabilities_physical(
                    records, models, {"F": "fib"}, device, geometry["roi_extent_mm"], geometry["roi_size"],
                    geometry["full_extent_mm"], geometry["full_size"], geometry["percentile"], roi_rule=ROI_RULE)
            renamed = [f"Case_{'P' if has_scar[c] else 'N'}_{c}" for c in case_ids]
            grid = (config.eval.threshold_grid_start, config.eval.threshold_grid_stop, config.eval.threshold_grid_step)
            saved = json.loads((V4 / run / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
            out[run][str(fold)] = {
                "prefix": tune_thresholds(probabilities, target, case_index, case_ids, *grid)["F"],
                "has_scar": tune_thresholds(probabilities, target, case_index, renamed, *grid)["F"],
                "saved": {"myo": saved["myo"], "scar": saved["scar"]}}
            print(run, fold, {a: round(out[run][str(fold)][a]["scar"], 3) for a in ("saved", *ARMS)}, flush=True)
            del nets, models, probabilities
            torch.cuda.empty_cache()
    return out


def oof_features(members: list[str], thresholds: dict, config, geometry, device, index, out: Path) -> None:
    """``v4_ensemble_oof.command_features`` with given per-fold thresholds -> patients_oof.csv, components_oof.csv."""
    patients, components = [], []
    for fold in range(5):
        split = json.loads((V4 / members[0] / f"fold_{fold}" / "split.json").read_text("utf-8"))
        cascades = []
        for run in members:
            nets = load_fold(V4 / run, fold, config, device)
            cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
        crop = {"crop": detector(fold, config, device)}
        for case_id in split["heldout"]:
            if index[case_id].dataset not in ("EMIDEC", "MyoPS"):
                continue
            with torch.no_grad():
                patient, rows, masks = describe_case(index[case_id], crop, thresholds[str(fold)], geometry, device,
                                                     cascades=cascades, return_masks=True)
            scar = masks["labels"] > 0
            as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
            spacing = tuple(float(s) for s in masks["spacing"])
            gt = masks["gt_scar"]
            patients.append({**patient, "fold": fold, "dice_scar": mask_dice(as_t(scar), as_t(gt)),
                             "hd95_scar": (mask_hd95(as_t(scar), as_t(gt), spacing)
                                           if gt.any() and scar.any() else float("nan")),
                             "scar_pred_nonempty": bool(scar.any())})
            components.extend({**row, "fold": fold} for row in rows)
        del cascades
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(patients).to_csv(out / "patients_oof.csv", index=False)
    pd.DataFrame(components).to_csv(out / "components_oof.csv", index=False)
    atomic_write_json({"members": members, "thresholds": thresholds}, out / "members.json")


def compare_arms(base: Path, names: tuple[str, str]) -> dict:
    eo.OUT = base                                      # ensemble_table reads <OUT>/<name>/
    a, b = (eo.ensemble_table(n) for n in names)
    result = {"means": {}, "paired": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]), ("MyoPS", ["MyoPS"])):
        sa, sb = a[a.dataset.isin(datasets)], b[b.dataset.isin(datasets)]
        result["means"][cohort] = {names[0]: eo.summary(sa), names[1]: eo.summary(sb)}
        result["paired"][f"{cohort}: {names[1]}-{names[0]}"] = eo.paired(sb, sa)
    return result


def command_thresholds(args) -> None:
    config, geometry, device = eo.setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    has_scar = flags()
    base = OUT / "gpu_thresholds"
    base.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    path = base / "validation_thresholds.json"
    if not path.exists():
        atomic_write_json(validation_thresholds(config, geometry, device, index, has_scar), path)
    val = json.loads(path.read_text("utf-8"))
    print(f"validation thresholds: {time.perf_counter() - started:.0f} s", flush=True)
    runs = [f"cv_nocmr_s{s}" for s in SEEDS]
    for arm in ARMS:
        out = base / f"ens3_{arm}"
        if not (out / "members.json").exists():
            mean = {str(k): {key: float(np.mean([val[r][str(k)][arm][key] for r in runs])) for key in ("myo", "scar")}
                    for k in range(5)}
            oof_features(runs, mean, config, geometry, device, index, out)
        print(f"ens3 {arm}: {time.perf_counter() - started:.0f} s", flush=True)
    nested = json.loads((OUT / "thresholds.json").read_text("utf-8"))
    for arm, rule in (("prefix", "prefix"), ("has_scar", "has_scar")):
        out = base / f"s2026_nested_{arm}"
        if not (out / "members.json").exists():
            thr = {}
            for k in range(5):
                saved = json.loads((V4 / "cv_nested_s2026" / f"fold_{k}" / "thresholds.json").read_text("utf-8"))
                scar = next(t["scar"] for t in nested["rules"][rule]["thresholds"] if t["fold"] == k)
                thr[str(k)] = {"myo": saved["myo"], "scar": scar}
            oof_features(["cv_nocmr_s2026"], thr, config, geometry, device, index, out)
        print(f"s2026 nested {arm}: {time.perf_counter() - started:.0f} s", flush=True)
    report = {"validation": {r: {k: {a: round(v[a]["scar"], 4) for a in ("saved", *ARMS)} | {
                  "myo_equal": abs(v["prefix"]["myo"] - v["has_scar"]["myo"]) < 1e-9,
                  "n_val_pathological": [v["prefix"]["n_val_pathological"], v["has_scar"]["n_val_pathological"]]}
                  for k, v in val[r].items()} for r in runs},
              "ens3": compare_arms(base, ("ens3_prefix", "ens3_has_scar")),
              "s2026_nested": compare_arms(base, ("s2026_nested_prefix", "s2026_nested_has_scar"))}
    saved_ens3 = pd.read_csv(V4 / "ensemble_oof/ens3/patients_oof.csv").set_index("case_id")
    ours = pd.read_csv(base / "ens3_prefix/patients_oof.csv").set_index("case_id")
    report["check_ens3_prefix_vs_5f"] = {
        "max_abs_dice_scar": float((ours.dice_scar - saved_ens3.loc[ours.index].dice_scar).abs().max()),
        "max_abs_dice_myo": float((ours.dice_myo - saved_ens3.loc[ours.index].dice_myo).abs().max())}
    p = report["ens3"]["paired"]["EMIDEC+MyoPS: ens3_has_scar-ens3_prefix"]
    report["accept_has_scar"] = bool(p["dice_scar_path_raw"][1] > 0 or p["dice_scar_all_l2"][1] > 0)
    atomic_write_json(report, base / "report.json")
    print(json.dumps({k: report[k] for k in ("check_ens3_prefix_vs_5f", "accept_has_scar")}, indent=1))
    for key in ("ens3", "s2026_nested"):
        print(key, json.dumps(report[key]["paired"], indent=1))
        print(json.dumps(report[key]["means"]["EMIDEC+MyoPS"], indent=1))


# --------------------------------------------------------------------------- B: calibration
def command_calibration(args) -> None:
    import v4_calibration as cal
    import v4_refine3d as r3
    from v4_nested_thresholds import load_cascade
    config, geometry, device = r3.setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    base = OUT / "gpu_calibration"
    base.mkdir(parents=True, exist_ok=True)
    rows_path = base / "patients.jsonl"
    if not rows_path.exists():
        rows, fits = [], {}
        started = time.perf_counter()
        for fold in range(5):
            nested = json.loads((V4 / "cv_nested_s2026" / f"fold_{fold}" / "split.json").read_text("utf-8"))
            outer = json.loads((V4 / "cv_nocmr_s2026" / f"fold_{fold}" / "split.json").read_text("utf-8"))
            parts = nested["inner_parts"]
            assert sorted(c for p in parts for c in p) == sorted(nested["outer_split"]["train"]
                                                                  + nested["outer_split"]["val"])
            assert not set(outer["heldout"]) & {c for p in parts for c in p}
            crop = detector(fold, config, device)

            def region_values(record, members):
                res, gt = cal.outputs(record, members, crop, geometry, device)
                m = res[0]
                region = (gt >= 1) | (m["myo"] >= 0.5)
                return m["p"].permute(0, 2, 3, 1)[region][:, 2].cpu().numpy().astype(float), \
                    (gt[region] == 2).cpu().numpy()

            fit = {}
            # nested: inner cascade j predicts its part (it never saw it)
            xs, ys = [], []
            for j, part in enumerate(parts):
                members = [load_cascade(V4 / "cv_nested_s2026" / f"fold_{fold}" / f"inner_{j}" / "models", config,
                                        device)]
                for case_id in part:
                    x, y = region_values(index[case_id], members)
                    xs.append(x), ys.append(y)
                del members
            x, y = np.concatenate(xs), np.concatenate(ys)
            fit["nested84"] = cal.fit_isotonic(x, y, True)
            fits[f"{fold}/nested84"] = {"pixels": int(len(y)), "patients": int(sum(len(p) for p in parts)),
                                        "levels": int(len(np.unique(fit["nested84"].y_thresholds_)))}
            # validation 11 of the outer model (as 7a)
            outer_model = [load_cascade(V4 / "cv_nocmr_s2026" / f"fold_{fold}" / "models", config, device)]
            xs, ys = [], []
            for case_id in outer["val"]:
                x, y = region_values(index[case_id], outer_model)
                xs.append(x), ys.append(y)
            x, y = np.concatenate(xs), np.concatenate(ys)
            fit["val11"] = cal.fit_isotonic(x, y, True)
            fits[f"{fold}/val11"] = {"pixels": int(len(y)), "patients": len(outer["val"]),
                                     "levels": int(len(np.unique(fit["val11"].y_thresholds_)))}
            for case_id in outer["heldout"]:
                record = index[case_id]
                if record.dataset not in ("EMIDEC", "MyoPS"):
                    continue
                p_raw, truth = region_values(record, outer_model)
                truth = truth.astype(float)
                row = {"fold": fold, "dataset": record.dataset, "case_id": case_id, "n": int(len(truth))}
                for label, conf in (("raw", p_raw), ("val11", fit["val11"].predict(p_raw)),
                                    ("nested84", fit["nested84"].predict(p_raw))):
                    row[f"cal_{label}"] = cal.binned(conf, truth).tolist()
                    row[f"brier_{label}"] = float(((conf - truth) ** 2).sum())
                    row[f"nll_{label}"] = float(-(truth * np.log(np.clip(conf, 1e-8, 1))
                                                  + (1 - truth) * np.log(np.clip(1 - conf, 1e-8, 1))).sum())
                rows.append(row)
            del outer_model
            torch.cuda.empty_cache()
            print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
        atomic_write_json(fits, base / "fits.json")
        with open(rows_path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    frame = pd.DataFrame([json.loads(line) for line in open(rows_path, encoding="utf-8")])
    rng = np.random.default_rng(2026)
    P = len(frame)
    weights = rng.multinomial(P, np.full(P, 1 / P), size=10_000).astype(float)
    report = {"n_patients": P, "fits": json.loads((base / "fits.json").read_text("utf-8"))}
    boots = {}
    for label in ("raw", "val11", "nested84"):
        B = np.stack([np.asarray(x) for x in frame[f"cal_{label}"]])
        point = cal.ece_from(B.sum(0))
        boots[label] = np.array([cal.ece_from(np.tensordot(w, B, axes=1))[0] for w in weights])
        report[label] = {"ece": [round(point[0], 4)] + cal.boot_ci(boots[label])[1:],
                         "conf_minus_freq": round(point[2], 4),
                         "brier": round(float(frame[f"brier_{label}"].sum() / frame.n.sum()), 5),
                         "nll": round(float(frame[f"nll_{label}"].sum() / frame.n.sum()), 5)}
    d = boots["nested84"] - boots["val11"]
    B_n = np.stack([np.asarray(x) for x in frame["cal_nested84"]]).sum(0)
    B_v = np.stack([np.asarray(x) for x in frame["cal_val11"]]).sum(0)
    report["delta_ece_nested84_minus_val11"] = [round(cal.ece_from(B_n)[0] - cal.ece_from(B_v)[0], 4),
                                                round(float(np.percentile(d, 2.5)), 4),
                                                round(float(np.percentile(d, 97.5)), 4)]
    report["claim_upper_ci_below_0.02_nested84_post_hoc"] = bool(report["nested84"]["ece"][2] < 0.02)
    atomic_write_json(report, base / "report.json")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("thresholds", "calibration"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"thresholds": command_thresholds, "calibration": command_calibration}[args.command](args)


if __name__ == "__main__":
    main()
