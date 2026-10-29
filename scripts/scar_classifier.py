"""Component classifier of predicted scar: regressions, boosting, EBM, conformal control.

Pre-registration: JOURNAL.md, "2026-09-27 (классификатор компонент рубца)" (Firth, L2) and
"2026-09-28 (бустинг, EBM, conformal risk control)".

    python scripts/scar_classifier.py features      # GPU, ~2 min: OOF + test components
    python scripts/scar_classifier.py evaluate      # CPU, nested leave-fold-out + test

Data come from ``outputs/cv_freq`` (fold networks, fold thresholds, ROI rule
``freq``).  Every out-of-fold patient is described by the fold model that never
saw it; EMIDEC test by each of the five fold models.  The outer loop leaves one
CV fold out; everything a method selects (C, threshold) is chosen by an inner
leave-fold-out on the remaining four folds only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.config import load_config
from cardiomri_gpu.datasets import emidec_records, myops_records
from cardiomri_gpu.determinism import RunContext
from cardiomri_gpu.models import build_models
from cardiomri_gpu.scar_classifier import (FEATURES, FirthLogistic, crc_threshold, describe_case,
                                           patient_dice)

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"
C_GRID = np.logspace(-3, 3, 13)
T_GRID = np.round(np.arange(0.0, 1.0, 0.01), 2)
# monotone direction per feature (FEATURES order): volume +, slices +, endocardial
# fraction free, uncertainty -, contrast +  (JOURNAL 2026-09-28)
MONOTONE = (1, 1, 0, -1, 1)
# columns the classifiers use; set from --feature-set in ``evaluate``
COLUMNS: list[str] = list(FEATURES)
GBM_GRID = [{"max_depth": d, "learning_rate": lr, "max_iter": it, "min_samples_leaf": leaf}
            for d in (2, 3) for lr in (0.05, 0.1) for it in (50, 150) for leaf in (10, 20)]
CRC_ALPHAS = (0.10, 0.20)
SEED = 2026


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #

def command_features(args) -> None:
    cv, out = Path(args.cv), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    context = RunContext.create(args.device, config.seed, config.precision, False)
    identity = json.loads((cv / "identity.json").read_text(encoding="utf-8"))
    geometry = {"roi_extent_mm": identity["roi_extent_mm"], "roi_size": config.data.roi_size,
                "full_extent_mm": identity["full_extent_mm"], "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": identity.get("roi_rule", "peak"),
                "myo_mode": identity.get("myo_mode", "myosegnet")}
    index = {r.case_id: r for r in emidec_records(EMIDEC_ROOT, config.data.split_manifest)
             + myops_records(MYOPS_ROOT)}
    assignment = json.loads((cv / "folds.json").read_text(encoding="utf-8"))
    ensemble = None
    if args.test_detector == "fold5":
        # the main configuration: EMIDEC test ROI from all five fold CropNets (REPORT §10.7);
        # OOF patients keep their own fold's detector -- the ensemble has seen them
        ensemble = []
        for fold in range(assignment["n_folds"]):
            net = build_models(config.model.channels, config.model.cbam_reduction,
                               config.model.num_classes, config.model.pde_steps,
                               config.model.crop_channels)["crop"]
            net.load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / "crop.pt",
                                           map_location="cpu", weights_only=True))
            ensemble.append(net.to(context.device).eval())
    cascades_all = None
    if args.test_ensemble:
        cascades_all, fold_thresholds = [], []
        for fold in range(assignment["n_folds"]):
            nets = build_models(config.model.channels, config.model.cbam_reduction,
                                config.model.num_classes, config.model.pde_steps,
                                config.model.crop_channels)
            for key in ("myo", "scar"):
                nets[key].load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / f"{key}.pt",
                                                     map_location="cpu", weights_only=True))
                nets[key].to(context.device).eval()
            cascades_all.append({"myo": nets["myo"], "scar": nets["scar"]})
            fold_thresholds.append(json.loads((cv / f"fold_{fold}" / "thresholds.json")
                                              .read_text("utf-8")))
        ensemble_thresholds = {k: float(np.mean([t[k] for t in fold_thresholds]))
                               for k in ("myo", "scar")}
        print(f"test ensemble of {len(cascades_all)} cascades, mean thresholds "
              f"{ensemble_thresholds}", flush=True)
    started = time.perf_counter()
    tables = {"oof": ([], []), "test": ([], [])}
    for fold in range(assignment["n_folds"]):
        models = build_models(config.model.channels, config.model.cbam_reduction,
                              config.model.num_classes, config.model.pde_steps,
                              config.model.crop_channels)
        for key in ("crop", "myo", "scar"):
            models[key].load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / f"{key}.pt",
                                                   map_location="cpu", weights_only=True))
            models[key].to(context.device).eval()
        thresholds = json.loads((cv / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        split = json.loads((cv / f"fold_{fold}" / "split.json").read_text("utf-8"))
        for cohort, ids in (("oof", split["heldout_emidec"] + split["heldout_myops"]),
                            ("test", assignment["emidec_test"])):
            patients, components = tables[cohort]
            cohort_models = (dict(models, crop=ensemble)
                             if cohort == "test" and ensemble is not None else models)
            use_ensemble = cohort == "test" and cascades_all is not None
            for case_id in ids:
                patient, rows = describe_case(
                    index[case_id], cohort_models,
                    ensemble_thresholds if use_ensemble else thresholds, geometry,
                    context.device, network=args.network,
                    cascades=cascades_all if use_ensemble else None, tta=args.tta,
                    oracle_myocardium=args.oracle_myo)
                patients.append({**patient, "fold": fold})
                components.extend({**row, "fold": fold} for row in rows)
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    for cohort, (patients, components) in tables.items():
        pd.DataFrame(patients).to_csv(out / f"patients_{cohort}.csv", index=False)
        pd.DataFrame(components).to_csv(out / f"components_{cohort}.csv", index=False)
    # sanity: keeping every component must reproduce the CV scores exactly
    scores = pd.read_csv(cv / "summary" / "all_scores.csv")
    for cohort, key in (("oof", "oof"), ("test", "emidec_test")):
        patients, components = (pd.read_csv(out / f"patients_{cohort}.csv"),
                                pd.read_csv(out / f"components_{cohort}.csv"))
        gaps = []
        for fold, block in patients.groupby("fold"):
            comps = components[components.fold == fold]
            ours = patient_dice(comps, block, np.ones(len(comps), bool))
            ref = (scores[(scores.cohort == key) & (scores.variant == "raw") &
                          (scores.fold == fold)].set_index("case_id").loc[block.case_id])
            gaps.append(np.abs(ours - ref.dice_scar.to_numpy()).max())
        print(f"sanity {cohort}: max |Dice(all components) - CV raw| = {max(gaps):.2e}")
    print(f"features done in {time.perf_counter() - started:.0f} s")


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #

def standardise(train: np.ndarray, *others: np.ndarray):
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1.0
    return [(a - mean) / std for a in (train, *others)]


def fit_predict(method: str, train, test, C=None) -> np.ndarray:
    """Probability (or score, for ``volume``) that each test component is true scar.

    ``C`` is the method's selected hyper-parameter: the L2 strength for ``l2``, a
    parameter dict for ``gbm``, unused otherwise.
    """
    if method == "volume":
        return test["log_volume"].to_numpy(float)
    X, Xt = standardise(train[COLUMNS].to_numpy(float), test[COLUMNS].to_numpy(float))
    y = train["is_true"].to_numpy(bool)
    if method == "l2":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(C=C, max_iter=5000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)
        return model.predict_proba(Xt)[:, 1]
    if method == "firth":
        return FirthLogistic().fit(X, y).predict_proba(Xt)[:, 1]
    if method == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(monotonic_cst=list(MONOTONE),
                                               l2_regularization=1.0, early_stopping=False,
                                               random_state=SEED, **C)
        return model.fit(X, y).predict_proba(Xt)[:, 1]
    if method in ("ebm", "ebm_mono"):
        from interpret.glassbox import ExplainableBoostingClassifier
        options = ({"monotone_constraints": list(MONOTONE), "interactions": 0}
                   if method == "ebm_mono" else {})
        model = ExplainableBoostingClassifier(random_state=SEED, **options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y.astype(int))
        return model.predict_proba(Xt)[:, 1]
    raise ValueError(method)


def coefficients(method: str, train, C: float | None = None) -> np.ndarray:
    (X,) = standardise(train[COLUMNS].to_numpy(float))
    y = train["is_true"].to_numpy(bool)
    if method == "firth":
        return FirthLogistic().fit(X, y).coef_[1:]
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(C=C, max_iter=5000).fit(X, y).coef_[0]


def inner_scores(method, comps, C=None) -> np.ndarray:
    """Leave-one-fold-out scores over the folds present in ``comps``."""
    scores = np.zeros(len(comps))
    for fold in sorted(comps.fold.unique()):
        held = (comps.fold == fold).to_numpy()
        scores[held] = fit_predict(method, comps[~held], comps[held], C)
    return scores


def thresholds_for(method: str, scores: np.ndarray) -> np.ndarray:
    if method == "volume":
        values = np.unique(scores)
        return np.concatenate([[-np.inf], (values[:-1] + values[1:]) / 2, [np.inf]])
    return T_GRID


def best_threshold(method, scores, comps, patients) -> tuple[float, float]:
    """Threshold maximising mean patient scar Dice; ties -> smallest threshold."""
    best = (-1.0, None)
    for t in thresholds_for(method, scores):
        value = float(patient_dice(comps, patients, scores >= t).mean())
        if value > best[0] + 1e-12:
            best = (value, float(t))
    return best[1], best[0]


def log_loss(y, p) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def select(method, comps, patients) -> tuple[dict, np.ndarray]:
    """Everything the method chooses, from inner leave-fold-out on ``comps`` only.

    Returns the choice and the inner leave-fold-out scores of the chosen setting
    (conformal calibration uses them).
    """
    if method in ("volume", "firth", "ebm", "ebm_mono"):
        scores = inner_scores(method, comps)
        t, value = best_threshold(method, scores, comps, patients)
        return {"C": None, "t": t, "inner_dice": value}, scores
    y = comps["is_true"].to_numpy(bool)
    grid = C_GRID if method.startswith("l2") else GBM_GRID
    candidates = []
    for C in grid:
        C = float(C) if method.startswith("l2") else C
        scores = inner_scores(base_method(method), comps, C)
        t, value = best_threshold(method, scores, comps, patients)
        candidates.append(({"C": C, "t": t, "inner_dice": value,
                            "inner_logloss": log_loss(y, scores)}, scores))
    if method in ("l2_A", "gbm"):   # hyper-parameter by log-loss, then the threshold
        return min(candidates, key=lambda c: c[0]["inner_logloss"])
    if method == "l2_B":        # C and threshold jointly by the target Dice; ties -> smaller C
        top = max(c[0]["inner_dice"] for c in candidates)
        return min((c for c in candidates if c[0]["inner_dice"] >= top - 1e-12),
                   key=lambda c: c[0]["C"])
    raise ValueError(method)


def base_method(method: str) -> str:
    return "l2" if method.startswith("l2") else method


def apply(method, choice, train, test, threshold: float | None = None) -> np.ndarray:
    t = choice["t"] if threshold is None else threshold
    return fit_predict(base_method(method), train, test, choice["C"]) >= t


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #

def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def summarise(patients: pd.DataFrame, dice_values: np.ndarray) -> dict:
    frame = patients.assign(dice=dice_values)
    normal = frame[~frame.has_true_scar]
    pathological = frame[frame.has_true_scar]
    return {"dice_all": float(frame.dice.mean()),
            "dice_pathological": float(pathological.dice.mean()),
            "fp_normals": int((normal.dice < 0.5).sum()), "n_normals": int(len(normal)),
            "lost_pathological": int((pathological.dice < 1e-6).sum())}


def feature_columns(feature_set: str, comps: pd.DataFrame) -> list[str]:
    """Columns of a pre-registered feature set (JOURNAL 2026-09-28)."""
    dec = sorted(c for c in comps.columns if c.startswith("dec_"))
    bot = sorted(c for c in comps.columns if c.startswith("bot_"))
    sets = {"hand": list(FEATURES), "dec": dec, "dec_hand": dec + list(FEATURES),
            "bot_hand": bot + list(FEATURES)}
    columns = sets[feature_set]
    if not columns or (feature_set != "hand" and not (dec if "dec" in feature_set else bot)):
        raise SystemExit(f"feature set {feature_set!r} needs `features --network` output")
    return columns


def command_evaluate(args) -> None:
    global COLUMNS
    out = Path(args.out)
    res = Path(args.results) if args.results else out
    res.mkdir(parents=True, exist_ok=True)
    comps = pd.read_csv(out / "components_oof.csv")
    patients = pd.read_csv(out / "patients_oof.csv")
    test_comps = pd.read_csv(out / "components_test.csv")
    test_patients = pd.read_csv(out / "patients_test.csv")
    COLUMNS = feature_columns(args.feature_set, comps)
    methods = tuple(["keep_all"] + [m for m in args.methods.split(",") if m])
    hand_only = args.feature_set == "hand"
    print(f"feature set {args.feature_set}: {len(COLUMNS)} columns; methods {methods[1:]}")
    learned = methods[1:]
    crc_names = [f"{m}+crc{int(a * 100)}" for m in learned for a in CRC_ALPHAS]
    print(f"OOF components: {len(comps)} (true {int(comps.is_true.sum())}, "
          f"false {int((~comps.is_true).sum())}); patients {len(patients)}")

    # ---------------- outer leave-fold-out on the OOF patients
    keep = {m: np.zeros(len(comps), bool) for m in list(methods) + crc_names}
    scores = {m: np.zeros(len(comps)) for m in methods}
    choices, coefs = [], []
    started = time.perf_counter()
    for fold in sorted(comps.fold.unique()):
        held = (comps.fold == fold).to_numpy()
        train, train_patients = comps[~held], patients[patients.fold != fold]
        keep["keep_all"][held] = True
        for method in learned:
            choice, inner = select(method, train, train_patients)
            scores[method][held] = fit_predict(base_method(method), train, comps[held],
                                               choice["C"])
            keep[method][held] = scores[method][held] >= choice["t"]
            for alpha in CRC_ALPHAS:
                lam = crc_threshold(train, train_patients, inner, alpha)
                choice[f"crc{int(alpha * 100)}"] = lam
                keep[f"{method}+crc{int(alpha * 100)}"][held] = scores[method][held] >= lam
            choices.append({"fold": int(fold), "method": method, **choice})
            if hand_only and method in ("l2_A", "l2_B", "firth"):
                coefs.append({"fold": int(fold), "method": method,
                              **dict(zip(FEATURES, coefficients(base_method(method), train,
                                                                choice["C"])))})
        print(f"outer fold {fold} done, {time.perf_counter() - started:.0f} s", flush=True)

    patient_table = patients[["case_id", "dataset", "has_true_scar"]].copy()
    for method in list(methods) + crc_names:
        patient_table[method] = patient_dice(comps, patients, keep[method])
    patient_table.to_csv(res / "oof_patient_dice.csv", index=False)
    rows = []
    for method in list(methods) + crc_names:
        row = {"method": method, **summarise(patients, patient_dice(comps, patients,
                                                                     keep[method]))}
        for dataset in ("EMIDEC", "MyoPS"):
            sub = (patients.dataset == dataset).to_numpy()
            row[f"dice_{dataset}"] = float(patient_dice(comps, patients, keep[method])[sub].mean())
        base = method.split("+")[0]
        row["component_auc"] = (auc(comps.is_true, scores[base]) if base != "keep_all"
                                else float("nan"))
        row["removed_true"] = int((comps.is_true & ~keep[method]).sum())
        row["removed_false"] = int((~comps.is_true & ~keep[method]).sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(res / "oof_methods.csv", index=False)
    pd.DataFrame(choices).to_csv(res / "oof_choices.csv", index=False)
    coef_frame = pd.DataFrame(coefs) if coefs else pd.DataFrame(columns=["method"] + COLUMNS)
    coef_frame.to_csv(res / "oof_coefficients.csv", index=False)
    print("\n== OOF, outer leave-fold-out (105 patients) ==")
    print(table.round(4).to_string(index=False))
    print("\n== choices per outer fold ==")
    print(pd.DataFrame(choices).round(4).to_string(index=False))
    print("\n== standardised coefficients over the 5 outer fits (mean ± sd) ==")
    if hand_only:
        stats = coef_frame.groupby("method")[list(FEATURES)].agg(["mean", "std"]).round(3)
        print(stats.to_string())

    # ---------------- final fit on all OOF patients -> EMIDEC test (once)
    final = {}
    for method in learned:
        final[method], _ = select(method, comps, patients)
        # conformal calibration on all 26 OOF normals, with their outer (unseen) scores
        for alpha in CRC_ALPHAS:
            final[method][f"crc{int(alpha * 100)}"] = crc_threshold(comps, patients,
                                                                    scores[method], alpha)
    test_scores = {m: fit_predict(base_method(m), comps, test_comps, final[m]["C"])
                   for m in learned}
    test_rows = []
    for fold, block in test_patients.groupby("fold"):
        selector = (test_comps.fold == fold).to_numpy()
        test_block = test_comps[selector]
        for method in list(methods) + crc_names:
            base = method.split("+")[0]
            if base == "keep_all":
                kept = np.ones(len(test_block), bool)
            else:
                key = "t" if "+" not in method else method.split("+")[1]
                kept = test_scores[base][selector] >= final[base][key]
            test_rows.append({"fold": int(fold), "method": method,
                              **summarise(block, patient_dice(test_block, block, kept))})
    test = pd.DataFrame(test_rows)
    test.to_csv(res / "test_methods.csv", index=False)
    summary = test.groupby("method", sort=False).agg(
        dice_all=("dice_all", "mean"), dice_all_sd=("dice_all", "std"),
        dice_pathological=("dice_pathological", "mean"),
        fp_normals=("fp_normals", lambda v: ",".join(str(int(x)) for x in v)),
        lost_pathological=("lost_pathological", "sum"),
        fp_rate=("fp_normals", lambda v: float(np.sum(v)) / (7 * len(v))))
    print("\n== final choices (all OOF) ==")
    print(json.dumps(final, indent=1))
    print("\n== EMIDEC test, 5 fold models ==")
    print(summary.round(4).to_string())
    json.dump(final, open(res / "final_choices.json", "w"), indent=2, default=str)

    if not hand_only or args.bootstrap <= 0:
        return
    # ---------------- stability: bootstrap over patients, final C
    rng = np.random.default_rng(2026)
    ids = patients.case_id.to_numpy()
    by_case = {c: g for c, g in comps.groupby("case_id")}
    boot = []
    for b in range(args.bootstrap):
        sample = rng.choice(ids, size=len(ids), replace=True)
        train = pd.concat([by_case[c] for c in sample if c in by_case], ignore_index=True)
        if train.is_true.nunique() < 2:
            continue
        for method in ("l2_A", "l2_B", "firth"):
            boot.append({"b": b, "method": method,
                         **dict(zip(FEATURES, coefficients(base_method(method), train,
                                                           final[method]["C"])))})
    boot = pd.DataFrame(boot)
    boot.to_csv(res / "bootstrap_coefficients.csv", index=False)
    full = {m: dict(zip(FEATURES, coefficients(base_method(m), comps, final[m]["C"])))
            for m in ("l2_A", "l2_B", "firth")}
    lines = []
    for method, group in boot.groupby("method"):
        for feature in FEATURES:
            values = group[feature].to_numpy()
            sign = np.sign(full[method][feature])
            lines.append({"method": method, "feature": feature,
                          "coef_full": full[method][feature],
                          "ci_low": float(np.quantile(values, 0.025)),
                          "ci_high": float(np.quantile(values, 0.975)),
                          "sign_agreement": float(np.mean(np.sign(values) == sign))})
    stability = pd.DataFrame(lines)
    stability.to_csv(res / "bootstrap_stability.csv", index=False)
    print(f"\n== bootstrap over patients ({args.bootstrap}), standardised coefficients ==")
    print(stability.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("features", "evaluate"))
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--cv", default="outputs/cv_freq")
    parser.add_argument("--out", default="outputs/scar_classifier")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--test-detector", default="fold", choices=("fold", "fold5"),
                        help="features: EMIDEC test ROI from the fold's CropNet or all five")
    parser.add_argument("--tta", action="store_true", help="features: flip TTA (4 flips)")
    parser.add_argument("--test-ensemble", action="store_true",
                        help="features: EMIDEC test by the average of the five fold cascades")
    parser.add_argument("--oracle-myo", action="store_true",
                        help="features: ground-truth myocardium fed to ScarSegNet (diagnostic)")
    parser.add_argument("--network", action="store_true",
                        help="features: also pool ScarSegNet activations per component")
    parser.add_argument("--feature-set", default="hand",
                        choices=("hand", "dec", "dec_hand", "bot_hand"))
    parser.add_argument("--methods", default="volume,l2_A,l2_B,firth,gbm,ebm,ebm_mono")
    parser.add_argument("--results", default=None,
                        help="evaluate: directory for results (default: --out)")
    args = parser.parse_args()
    {"features": command_features, "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
