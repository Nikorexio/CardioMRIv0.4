"""Named pipeline versions: list, evaluate, (re)train, choose the main one.

The registry is ``configs/pipeline_versions.json``.  A version names a weights
directory (a CV run of ``scripts/cv_joint.py``: five fold cascades, thresholds,
fold assignment), the recipe that produced it, the inference mode and the
post-processing.  Weights directories are never overwritten, so "rolling back" is
choosing another name.

    python scripts/pipeline_version.py list
    python scripts/pipeline_version.py evaluate --version v1_ens
    python scripts/pipeline_version.py train --version v3_myow5 --out outputs/cv_myow5_moredata
    python scripts/pipeline_version.py train --version v2_refine --out outputs/x --reproduce
    python scripts/pipeline_version.py set-main v1_ens

``evaluate`` writes ``outputs/versions/<version>/``: component features (OOF by
each fold's own cascade; EMIDEC test by the version's inference mode), the
component classifier, and ``summary.json`` with the headline numbers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardiomri_gpu import paths  # noqa: E402

from cardiomri_gpu.scar_classifier import patient_dice  # noqa: E402

REGISTRY = ROOT / "configs" / "pipeline_versions.json"


def load() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def save(registry: dict) -> None:
    temporary = REGISTRY.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    temporary.replace(REGISTRY)


def version_of(registry: dict, name: str) -> dict:
    if name not in registry["versions"]:
        raise SystemExit(f"unknown version {name!r}; known: {sorted(registry['versions'])}")
    return registry["versions"][name]


def check_weights(version: dict) -> Path:
    weights = ROOT / paths.resolve(version["weights"])
    identity = json.loads((weights / "identity.json").read_text(encoding="utf-8"))
    expected = version["inference"]
    for key in ("roi_rule", "myo_mode"):
        found = identity.get(key, "peak" if key == "roi_rule" else "myosegnet")
        if found != expected[key]:
            raise SystemExit(f"{weights}: {key} = {found!r}, registry says {expected[key]!r}")
    return weights


def summarise(out: Path) -> dict:
    patients = pd.read_csv(out / "patients_test.csv")
    components = pd.read_csv(out / "components_test.csv")
    frames = []
    for fold, block in patients.groupby("fold"):
        chosen = components[components.fold == fold]
        frames.append(block.assign(scar=patient_dice(chosen, block, np.ones(len(chosen), bool))))
    test = pd.concat(frames)
    per_patient = test.groupby("case_id").agg(myo=("dice_myo", "mean"), hd=("hd95_myo", "mean"),
                                              scar=("scar", "mean"),
                                              pathological=("has_true_scar", "first"))
    methods = pd.read_csv(out / "test_methods.csv")
    l2 = methods[methods.method == "l2_A"]
    oof = pd.read_csv(out / "oof_methods.csv").set_index("method")
    oof_patients = pd.read_csv(out / "patients_oof.csv")
    return {
        "test_dice_myo": round(float(per_patient.myo.mean()), 4),
        "test_hd95_myo_mm": round(float(per_patient.hd.mean()), 3),
        "test_dice_scar_pathological_raw": round(float(per_patient[per_patient.pathological]
                                                       .scar.mean()), 4),
        "test_dice_scar_all_l2": round(float(l2.dice_all.mean()), 4),
        "test_dice_scar_pathological_l2": round(float(l2.dice_pathological.mean()), 4),
        "test_false_scar_normals_l2": f"{int(l2.fp_normals.sum())}/{int(l2.n_normals.sum())}",
        "oof_dice_myo": round(float(oof_patients.dice_myo.mean()), 4),
        "oof_dice_scar_pathological_raw": round(float(oof.loc["keep_all", "dice_pathological"]), 4),
        "oof_dice_scar_all_l2": round(float(oof.loc["l2_A", "dice_all"]), 4),
        "oof_false_scar_normals_l2": f"{int(oof.loc['l2_A', 'fp_normals'])}/26",
    }


def command_list(args) -> None:
    registry = load()
    for name, version in registry["versions"].items():
        mark = "*" if name == registry["main"] else " "
        summary = ROOT / "outputs" / "versions" / name / "summary.json"
        extra = ""
        if summary.exists():
            s = json.loads(summary.read_text(encoding="utf-8"))
            extra = (f"  test: myo {s['test_dice_myo']}, scar+L2 {s['test_dice_scar_all_l2']}, "
                     f"FP {s['test_false_scar_normals_l2']}")
        print(f"{mark} {name:12s} [{version['status']}] {version['weights']}{extra}")
    print("(* = main)")


def command_evaluate(args) -> None:
    registry = load()
    version = version_of(registry, args.version)
    out = ROOT / "outputs" / "versions" / args.version
    if version.get("evaluate_recipe"):
        # versions scored by their own script (the control U-Nets: scripts/cv_controls.py),
        # which writes outputs/versions/<name>/summary.json itself
        subprocess.run([sys.executable, "-W", "ignore", *version["evaluate_recipe"]],
                       check=True, cwd=ROOT)
        print((out / "summary.json").read_text(encoding="utf-8"))
        return
    weights = check_weights(version)
    inference = version["inference"]
    features = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "scar_classifier.py"),
                "features", "--cv", str(weights), "--out", str(out),
                "--test-detector", inference["detector"]]
    if inference["segmenters"] == "ensemble":
        features.append("--test-ensemble")
    if inference.get("tta"):
        features.append("--tta")
    subprocess.run(features, check=True, cwd=ROOT)
    subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / "scar_classifier.py"),
                    "evaluate", "--out", str(out), "--methods", version["postprocess"],
                    "--bootstrap", "0"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    summary = {"version": args.version, **summarise(out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def command_train(args) -> None:
    registry = load()
    version = version_of(registry, args.version)
    target = Path(args.out)
    if target.resolve() == (ROOT / paths.resolve(version["weights"])).resolve():
        raise SystemExit("refusing to overwrite a registered weights directory; use a new --out")
    key = "reproduce_recipe" if args.reproduce else "from_scratch_recipe"
    if version.get("train_command"):
        raise SystemExit(f"{args.version} is not trained by Python; run: {version['train_command']}")
    # a recipe is one command or a chain of commands (list of lists), run in order;
    # "{out}" is the new weights directory ("{out}_train" an intermediate one)
    recipe = version[key]
    steps = recipe if recipe and isinstance(recipe[0], list) else [recipe]
    for step in steps:
        command = [part.replace("{out}", str(target)) for part in step]
        print("running:", " ".join(command), flush=True)
        subprocess.run([sys.executable, *command], check=True, cwd=ROOT)


def command_set_main(args) -> None:
    registry = load()
    version_of(registry, args.version)
    previous = registry["main"]
    registry["main"] = args.version
    registry["versions"][args.version]["status"] = "main"
    if previous != args.version:
        registry["versions"][previous]["status"] = f"former main (until {args.version})"
    save(registry)
    print(f"main: {previous} -> {args.version}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--version", required=True)
    train = sub.add_parser("train")
    train.add_argument("--version", required=True)
    train.add_argument("--out", required=True, help="new weights directory (never an existing one)")
    train.add_argument("--reproduce", action="store_true",
                       help="use the recipe that produced the registered weights (reuses "
                            "earlier networks) instead of training every stage from scratch")
    set_main = sub.add_parser("set-main")
    set_main.add_argument("version")
    args = parser.parse_args()
    {"list": command_list, "evaluate": command_evaluate, "train": command_train,
     "set-main": command_set_main}[args.command](args)


if __name__ == "__main__":
    main()
