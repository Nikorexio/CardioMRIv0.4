"""Stage 4 (PLAN.md): false-scar filter after the cascade, retrained on the v0.4 out-of-fold data.

Pre-registration: JOURNAL.md, "этап 4 — фильтр ложного рубца; ПРЕДРЕГИСТРАЦИЯ".

``features``  components of predicted scar on the out-of-fold patients of one CV run (the fold's own
              cascade, thresholds and detector v2; pad mode ``masked``).  Test sets are not touched.
``evaluate``  outer leave-fold-out on the OOF components of each run (seed), the v1 machinery of
              ``scripts/scar_classifier.py`` (inner leave-fold-out picks C by log-loss, then the
              threshold by patient Dice).  Branches:
                * ``keep_all`` -- no filter;
                * ``l2_A``     -- v1 classifier on the 5 hand features;
                * ``l2_A_ds``  -- the same with every feature z-scored per dataset (statistics of the
                                  outer training components of that dataset);
                * the ``hnm`` runs (ScarSegNet retrained with hard negative mining) with ``l2_A``;
              plus leave-one-dataset-out transfer of ``l2_A`` (descriptive).

    python -I scripts/v4_scar_filter.py features --cv outputs/v4/cv_base_s2026 --out outputs/v4/scar_filter/base_s2026
    python -I scripts/v4_scar_filter.py evaluate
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

import scar_classifier as sc  # noqa: E402  (v1 selection / fitting functions)
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.darts import build_scar, load_genotype  # noqa: E402
from cardiomri_gpu.datasets import manifest_records, set_pad_mode  # noqa: E402
from cardiomri_gpu.determinism import RunContext  # noqa: E402
from cardiomri_gpu.models import CropNet, build_models, scar_arch  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402

MANIFEST = ROOT / "data/v4_manifest.csv"
DETECTOR = ROOT / "outputs/v4/detector"
OUT = ROOT / "outputs/v4/scar_filter"
LGE = ("EMIDEC", "MyoPS", "CMR-MULTI-LGE")
SEEDS = (2026, 2027, 2028)


def load_fold(cv: Path, fold: int, config, device) -> dict:
    arch = scar_arch(cv / f"fold_{fold}" / "models")
    nets = build_models(config.model.channels, config.model.cbam_reduction, config.model.num_classes,
                        arch.get("pde_steps", config.model.pde_steps), config.model.crop_channels,
                        learn_pde=arch.get("learn_pde", True))
    genotype = load_genotype(cv / f"fold_{fold}" / "models")
    if genotype is not None:
        nets["scar"] = build_scar(config, genotype)
    for key in ("myo", "scar"):
        nets[key].load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / f"{key}.pt",
                                             map_location="cpu", weights_only=True))
        nets[key].to(device).eval()
    crop = CropNet(tuple(config.model.crop_channels))
    crop.load_state_dict(torch.load(DETECTOR / f"fold_{fold}" / "crop.pt", map_location="cpu",
                                    weights_only=True))
    return {"myo": nets["myo"], "scar": nets["scar"], "crop": [crop.to(device).eval()]}


def command_features(args) -> None:
    cv, out = Path(args.cv), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_pad_mode("masked")
    identity = json.loads((cv / "identity.json").read_text(encoding="utf-8"))
    coupling = identity.get("coupling", "standard")
    set_coupling("standard" if coupling == "crossfit" else coupling)   # inference side of the run
    config = load_config(ROOT / "configs/joint_physical.yaml")
    context = RunContext.create(args.device, config.seed, config.precision, False)
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": "freq", "myo_mode": "myosegnet"}
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    patients, components = [], []
    started = time.perf_counter()
    for fold in range(5):
        models = load_fold(cv, fold, config, context.device)
        source = Path(args.thresholds_from) if args.thresholds_from else cv   # stage 5c: nested
        thresholds = json.loads((source / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        split = json.loads((cv / f"fold_{fold}" / "split.json").read_text("utf-8"))
        for case_id in split["heldout"]:
            with torch.no_grad():
                patient, rows = describe_case(index[case_id], models, thresholds, geometry,
                                              context.device)
            patients.append({**patient, "fold": fold})
            components.extend({**row, "fold": fold} for row in rows)
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    patients, components = pd.DataFrame(patients), pd.DataFrame(components)
    patients.to_csv(out / "patients_oof.csv", index=False)
    components.to_csv(out / "components_oof.csv", index=False)
    # sanity: keeping every component reproduces the CV raw scar Dice
    scored = Path(args.thresholds_from) if args.thresholds_from else cv
    scores = pd.read_csv(scored / "oof_scores.csv").set_index("case_id").loc[patients.case_id]
    ours = patient_dice(components, patients, np.ones(len(components), bool))
    print(f"sanity: max |Dice(all components) - CV raw| = "
          f"{np.abs(ours - scores.dice_scar.to_numpy()).max():.2e}")


# --------------------------------------------------------------------------- #
def dataset_zscore(train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """Every feature z-scored within its dataset with the statistics of ``train``."""
    stats = train.groupby("dataset")[list(FEATURES)].agg(["mean", "std"])
    out = []
    for frame in (train, *others):
        frame = frame.copy()
        for feature in FEATURES:
            mean = frame.dataset.map(stats[(feature, "mean")])
            std = frame.dataset.map(stats[(feature, "std")]).replace(0, 1.0).fillna(1.0)
            frame[feature] = (frame[feature] - mean.fillna(0.0)) / std
        out.append(frame)
    return out


def outer_keep(comps: pd.DataFrame, patients: pd.DataFrame, method: str) -> tuple[np.ndarray, list]:
    keep = np.zeros(len(comps), bool)
    choices = []
    for fold in sorted(patients.fold.unique()):
        held = (comps.fold == fold).to_numpy()
        train, test = comps[~held], comps[held]
        train_patients = patients[patients.fold != fold]
        if method == "l2_A_ds":
            train, test = dataset_zscore(train, test)
        choice, _ = sc.select("l2_A", train, train_patients)
        if held.any():
            keep[held] = sc.fit_predict("l2", train, test, choice["C"]) >= choice["t"]
        choices.append({"fold": int(fold), "method": method, **choice})
    return keep, choices


def lodo(comps: pd.DataFrame, patients: pd.DataFrame) -> list[dict]:
    """Leave one dataset out: l2_A chosen on two datasets (inner leave-fold-out), applied to the
    third.  Descriptive transfer check."""
    rows = []
    for dataset in LGE:
        held = (comps.dataset == dataset).to_numpy()
        train_patients = patients[patients.dataset != dataset]
        test_patients = patients[patients.dataset == dataset]
        choice, _ = sc.select("l2_A", comps[~held], train_patients)
        keep = sc.fit_predict("l2", comps[~held], comps[held], choice["C"]) >= choice["t"]
        rows.append({"held_out_dataset": dataset, **sc.summarise(
            test_patients, patient_dice(comps[held], test_patients, keep))})
    return rows


def bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def command_evaluate(args) -> None:
    sc.COLUMNS = list(FEATURES)
    runs = {f"{variant}_s{seed}": (variant, seed) for variant in args.variants.split(",")
            for seed in SEEDS if (OUT / f"{variant}_s{seed}" / "components_oof.csv").exists()}
    table, per_patient, choices, transfer = [], [], [], []
    for name, (variant, seed) in runs.items():
        comps = pd.read_csv(OUT / name / "components_oof.csv")
        patients = pd.read_csv(OUT / name / "patients_oof.csv")
        methods = ("keep_all", "l2_A", "l2_A_ds") if variant == "base" else ("keep_all", "l2_A")
        for method in methods:
            if method == "keep_all":
                keep = np.ones(len(comps), bool)
            else:
                keep, chosen = outer_keep(comps, patients, method)
                choices += [{**c, "run": name} for c in chosen]
            dice = patient_dice(comps, patients, keep)
            label = f"{variant}+{method}"
            row = {"run": name, "variant": variant, "seed": seed, "method": label,
                   **sc.summarise(patients, dice)}
            for dataset in LGE:
                sub = (patients.dataset == dataset).to_numpy()
                row[f"dice_all_{dataset}"] = float(dice[sub].mean())
                row[f"dice_path_{dataset}"] = float(dice[sub & patients.has_true_scar.to_numpy()].mean())
            row["removed_true"] = int((comps.is_true & ~keep).sum())
            row["removed_false"] = int((~comps.is_true & ~keep).sum())
            table.append(row)
            per_patient.append(pd.DataFrame({"case_id": patients.case_id, "dataset": patients.dataset,
                                             "has_true_scar": patients.has_true_scar,
                                             "method": label, "seed": seed, "dice": dice}))
        if variant == "base":
            transfer += [{**r, "run": name} for r in lodo(comps, patients)]
        print(f"{name}: done", flush=True)
    table = pd.DataFrame(table)
    per_patient = pd.concat(per_patient, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "oof_methods_by_seed.csv", index=False)
    per_patient.to_csv(OUT / "oof_patient_dice.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "oof_choices.csv", index=False)
    pd.DataFrame(transfer).to_csv(OUT / "lodo_transfer.csv", index=False)
    cols = ["dice_all", "dice_pathological", "fp_normals", "lost_pathological"] + \
           [f"dice_all_{d}" for d in LGE]
    mean = table.groupby("method")[cols].mean().round(4)
    print("\n== OOF (140 patients), mean over seeds ==")
    print(mean.to_string())
    print("\n== per seed ==")
    print(table[["method", "seed", "dice_all", "dice_pathological", "fp_normals",
                 "lost_pathological"]].round(4).to_string(index=False))
    # paired comparisons on seed-averaged patient Dice, against base+l2_A
    wide = per_patient.groupby(["case_id", "method"]).dice.mean().unstack()
    comparisons = {m: bootstrap((wide[m] - wide["base+l2_A"]).to_numpy())
                   for m in wide.columns if m != "base+l2_A"}
    print("\n== seed-averaged patient Dice, method - base+l2_A: mean [95% CI] ==")
    print(json.dumps(comparisons, indent=1))
    transfer = pd.DataFrame(transfer)
    print("\n== leave-one-dataset-out transfer of l2_A (mean over seeds) ==")
    print(transfer.groupby("held_out_dataset")[["dice_all", "dice_pathological", "fp_normals",
                                                "lost_pathological"]].mean().round(4).to_string())
    (OUT / "summary.json").write_text(json.dumps({
        "mean_over_seeds": mean.to_dict(orient="index"), "paired_vs_base_l2_A": comparisons,
        "lodo": transfer.groupby("held_out_dataset").mean(numeric_only=True).round(4)
        .to_dict(orient="index")}, indent=2, ensure_ascii=False), encoding="utf-8")


def command_evaluate_nocmr(args) -> None:
    """Ablation 'v4 without CMR-MULTI' (JOURNAL 2026-10-16): the filter is trained on EMIDEC + MyoPS
    components only (as in v1); the 105 EMIDEC + MyoPS patients get outer leave-fold-out decisions;
    the CMR-MULTI held-out cases (a set the cascade never saw) get the filter fitted on all EMIDEC +
    MyoPS components."""
    sc.COLUMNS = list(FEATURES)
    rows, per_patient = [], []
    seeds = [int(x) for x in args.seeds.split(",")]
    for seed in seeds:
        folder = OUT / f"{args.variant}_s{seed}"
        comps = pd.read_csv(folder / "components_oof.csv")
        patients = pd.read_csv(folder / "patients_oof.csv")
        em_c = comps[comps.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
        em_p = patients[patients.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
        cmr_c = comps[comps.dataset == "CMR-MULTI-LGE"].reset_index(drop=True)
        cmr_p = patients[patients.dataset == "CMR-MULTI-LGE"].reset_index(drop=True)
        keep, _ = outer_keep(em_c, em_p, "l2_A")
        choice, _ = sc.select("l2_A", em_c, em_p)
        cmr_keep = (sc.fit_predict("l2", em_c, cmr_c, choice["C"]) >= choice["t"]
                    if len(cmr_c) else np.zeros(0, bool))
        v = args.variant
        for label, c, p, k in ((f"{v}+keep_all", em_c, em_p, np.ones(len(em_c), bool)),
                               (f"{v}+l2_A", em_c, em_p, keep),
                               (f"{v}+keep_all", cmr_c, cmr_p, np.ones(len(cmr_c), bool)),
                               (f"{v}+l2_A", cmr_c, cmr_p, cmr_keep)):
            dice = patient_dice(c, p, k)
            rows.append({"seed": seed, "method": label, "cohort": p.dataset.iloc[0] if
                         p.dataset.nunique() == 1 else "EMIDEC+MyoPS", **sc.summarise(p, dice)})
            per_patient.append(pd.DataFrame({"case_id": p.case_id, "dataset": p.dataset,
                                             "has_true_scar": p.has_true_scar, "method": label,
                                             "seed": seed, "dice": dice}))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{args.variant}_methods_by_seed.csv", index=False)
    pd.concat(per_patient, ignore_index=True).to_csv(OUT / f"{args.variant}_patient_dice.csv", index=False)
    print(table.groupby(["cohort", "method"])[["dice_all", "dice_pathological", "fp_normals",
                                                "lost_pathological"]].mean().round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("features", "evaluate", "evaluate-nocmr"))
    parser.add_argument("--cv", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variants", default="base,hnm")
    parser.add_argument("--variant", default="nocmr", help="evaluate-nocmr: run prefix (nocmr, k1, ...)")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--thresholds-from", default=None,
                        help="features: take fold thresholds from this run instead of --cv (stage 5c)")
    args = parser.parse_args()
    {"features": command_features, "evaluate": command_evaluate,
     "evaluate-nocmr": command_evaluate_nocmr}[args.command](args)


if __name__ == "__main__":
    main()
