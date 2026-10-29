"""Stage 7c-f: L2 scar filter with extended component features for the seed ensembles.

Pre-registration: JOURNAL.md, "7c-f — фильтр для edl_ens3 с расширенными признаками; ПРЕДРЕГИСТРАЦИЯ".

``features``  per held-out patient: ensemble components (``describe_case(cascades=...)``, as stage 5f) plus, per
              component, max_unc, mean_prob, max_prob of the ensemble and the mean SD of the scar probability between
              the members (each member predicted separately).
``compare``   outer leave-fold-out L2 with the 5 hand features and with the extended set; paired comparisons.

    python -I scripts/v4_filter_ext.py features --ensemble edl_ens3
    python -I scripts/v4_filter_ext.py compare
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
import v4_ensemble_oof as e  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import load_case, manifest_records  # noqa: E402
from cardiomri_gpu.inference import locate_heart, predict_cascade  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_scar_filter import load_fold, outer_keep  # noqa: E402

OUT = e.OUT / "filter_ext"
EXTRA = ["max_unc", "mean_prob", "max_prob", "disagreement"]


def command_features(args) -> None:
    config, geometry, device = e.setup(args.device)
    members = e.ENSEMBLES[args.ensemble]
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    out = OUT / args.ensemble
    out.mkdir(parents=True, exist_ok=True)
    patients, components = [], []
    for fold in range(5):
        split = json.loads((e.V4 / members[0] / f"fold_{fold}" / "split.json").read_text("utf-8"))
        cascades = [{k: v for k, v in load_fold(e.V4 / run, fold, config, device).items() if k != "crop"}
                    for run in members]
        thr = [json.loads((e.V4 / run / f"fold_{fold}" / "thresholds.json").read_text("utf-8")) for run in members]
        mean = {k: float(np.mean([t[k] for t in thr])) for k in ("myo", "scar")}
        crop = {"crop": detector(fold, config, device)}
        for case_id in split["heldout"]:
            record = index[case_id]
            with torch.no_grad():
                patient, rows, masks = describe_case(record, crop, mean, geometry, device, cascades=cascades,
                                                     return_masks=True)
                image, _, spacing = load_case(record, device)
                sp = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
                centre = locate_heart(image, sp, crop["crop"], geometry["full_extent_mm"], geometry["full_size"], 0.5,
                                      geometry["percentile"], geometry["roi_rule"])
                per = [predict_cascade(image, sp, [c], centre, geometry["roi_extent_mm"], geometry["roi_size"],
                                       geometry["percentile"]) for c in cascades]
            vol = lambda t: t.permute(1, 2, 0).contiguous().cpu().numpy()  # noqa: E731  (H, W, S) like the labels
            scar = np.stack([vol(p.scar) for p in per])                     # (M, H, W, S)
            unc = np.mean([vol(p.uncertainty) for p in per], axis=0)
            mean_scar, sd_scar = scar.mean(0), scar.std(0)
            labels = masks["labels"]
            for row in rows:
                sel = labels == row["component"]
                row.update({"max_unc": float(unc[sel].max()), "mean_prob": float(mean_scar[sel].mean()),
                            "max_prob": float(mean_scar[sel].max()), "disagreement": float(sd_scar[sel].mean()),
                            "fold": fold})
            components.extend(rows)
            patients.append({**patient, "fold": fold})
        print(f"{args.ensemble} fold {fold}", flush=True)
    pd.DataFrame(patients).to_csv(out / "patients_oof.csv", index=False)
    pd.DataFrame(components).to_csv(out / "components_oof.csv", index=False)


def filtered(name: str, columns: list[str]) -> pd.DataFrame:
    sc.COLUMNS = list(columns)
    p = pd.read_csv(OUT / name / "patients_oof.csv")
    c = pd.read_csv(OUT / name / "components_oof.csv")
    p = p[p.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    c = c[c.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    keep, _ = outer_keep(c, p, "l2_A")
    p["dice_l2"] = patient_dice(c, p, keep)
    p["dice_scar"] = patient_dice(c, p, np.ones(len(c), bool))
    p["lost"] = p.has_true_scar & (p.dice_l2 < 1e-6)
    p["fp_l2"] = ~p.has_true_scar & (p.dice_l2 < 0.5)
    p["hd95_scar"] = np.nan
    p["scar_pred_nonempty"] = p.case_id.map(c.groupby("case_id").size()).fillna(0) > 0
    sc.COLUMNS = list(FEATURES)
    return p[["dataset", "case_id", "has_true_scar", "dice_myo", "hd95_myo", "dice_scar", "hd95_scar",
              "scar_pred_nonempty", "dice_l2", "lost", "fp_l2"]]


def command_compare(args) -> None:
    ext = list(FEATURES) + EXTRA
    tables = {"ens3+L2": filtered("ens3", FEATURES), "ens3+L2ext": filtered("ens3", ext),
              "edl_ens3+L2": filtered("edl_ens3", FEATURES), "edl_ens3+L2ext": filtered("edl_ens3", ext)}
    result = {"means": {}, "paired": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]), ("MyoPS", ["MyoPS"])):
        sub = {n: t[t.dataset.isin(datasets)] for n, t in tables.items()}
        result["means"][cohort] = {n: e.summary(t) for n, t in sub.items()}
        for a in ("edl_ens3+L2ext", "edl_ens3+L2", "ens3+L2ext"):
            result["paired"][f"{cohort}: {a} - ens3+L2"] = e.paired(sub[a], sub["ens3+L2"])
    em = result["paired"]["EMIDEC+MyoPS: edl_ens3+L2ext - ens3+L2"]["dice_scar_all_l2"]
    result["rule_one_system"] = {"delta_all_l2": em, "non_inferior_0.02": em[1] > -0.02}
    atomic_write_json(result, OUT / "compare.json")
    print(json.dumps(result, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("features", "compare"))
    parser.add_argument("--ensemble", default="edl_ens3")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"features": command_features, "compare": command_compare}[args.command](args)


if __name__ == "__main__":
    main()
