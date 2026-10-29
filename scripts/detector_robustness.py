"""Robustness of the CropNet heart detector: rules, seed ensembles, oracle cascade.

Pre-registration (criterion fixed before the first comparison): JOURNAL.md,
entry "2026-09-23 (устойчивость детектора CropNet)".  In short -- selection on the
out-of-fold patients of the 5-fold CV only; primary criterion is the number of
gross misses (ROI centre > 20 mm from the ground-truth heart centre); EMIDEC test
is scored once, after the decision is written down.

Sub-commands (all write under ``--out``, default ``outputs/detector``):

``train``    extra CropNets per CV fold with other seeds, on exactly the fold's
             training patients and in the same performance mode as the CV run.
             Interruptible (Ctrl+C or ``<out>/STOP``); the same command resumes.
``probe``    centre error of every rule x detector (single seeds and the seed
             ensemble; on ``--cohort test`` also the 5-fold ensemble).  Pure
             inference.
``cascade``  full FibroSegNet cascade with the ROI centre from selected
             rule/detector pairs and from the ground truth (oracle), fold
             thresholds, no post-processing.
``summary``  tables from the CSVs.
``runs``     the fixed rule applied to the detectors of the fixed-split runs
             (``outputs/runs/joint_physical``, ``joint_noreflow``).

    python scripts/detector_robustness.py train
    python scripts/detector_robustness.py probe --cohort oof
    python scripts/detector_robustness.py summary --cohort oof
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.checkpoint import AsyncWriter, StageCheckpointer, StopController, StopRequested
from cardiomri_gpu.config import load_config
from cardiomri_gpu.datasets import (build_physical_cache, decode_label, emidec_records,
                                    heart_region, load_case, myops_records)
from cardiomri_gpu.determinism import RunContext, seed_everything
from cardiomri_gpu.engine import Trainer
from cardiomri_gpu.geometry import frame_window, mask_centre, resample
from cardiomri_gpu.inference import locate_heart, predict_volume_physical
from cardiomri_gpu.localize import RULES, centre_error_mm, detector_probability, locate
from cardiomri_gpu.metrics import dice, hd95
from cardiomri_gpu.models import build_models, CropNet
from cardiomri_gpu.runlog import RunLogger

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"
CV = Path("outputs/cv")
ORIGINAL_SEED = 2026
GROSS_MM = 20.0


# --------------------------------------------------------------------------- #
# shared
# --------------------------------------------------------------------------- #

def setup(args):
    config = load_config(args.config)
    context = RunContext.create(args.device, config.seed, config.precision,
                                config.strict_determinism)
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size,
                "full_extent_mm": 360.0, "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high)}
    emidec = emidec_records(EMIDEC_ROOT, config.data.split_manifest)
    myops = myops_records(MYOPS_ROOT)
    index = {r.case_id: r for r in emidec + myops}
    assignment = json.loads((CV / "folds.json").read_text(encoding="utf-8"))
    return config, context, geometry, index, assignment


def fold_split(fold: int) -> dict:
    return json.loads((CV / f"fold_{fold}" / "split.json").read_text(encoding="utf-8"))


def seeds_of(args) -> list[int]:
    return [int(s) for s in args.seeds.split(",")]


def load_crop(path: Path, config, device) -> CropNet:
    net = CropNet(tuple(config.model.crop_channels))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def fold_detectors(fold: int, out: Path, seeds, config, device) -> dict[int, CropNet]:
    """Seed -> CropNet of this fold: the CV original plus every extra that exists."""
    nets = {ORIGINAL_SEED: load_crop(CV / f"fold_{fold}" / "models" / "crop.pt", config, device)}
    for seed in seeds:
        path = out / f"fold_{fold}" / f"crop_seed{seed}.pt"
        if path.exists():
            nets[seed] = load_crop(path, config, device)
    return nets


def fold_cascade(fold: int, config, device) -> dict:
    models = build_models(config.model.channels, config.model.cbam_reduction,
                          config.model.num_classes, config.model.pde_steps,
                          config.model.crop_channels)
    for key in ("crop", "myo", "scar"):
        models[key].load_state_dict(torch.load(CV / f"fold_{fold}" / "models" / f"{key}.pt",
                                               map_location="cpu", weights_only=True))
        models[key].to(device).eval()
    return {k: models[k] for k in ("crop", "myo", "scar")}


class CaseStore:
    """Cases loaded once, with the ground-truth heart centre and frame area."""

    def __init__(self, index, geometry, device):
        self.index, self.geometry, self.device = index, geometry, device
        self._cases: dict = {}

    def get(self, case_id: str) -> dict:
        if case_id not in self._cases:
            record = self.index[case_id]
            image, label, spacing = load_case(record, self.device)
            spacing = tuple(float(v) for v in (list(spacing) + [1.0, 1.0, 1.0])[:3])
            heart = heart_region(label, record.dataset).any(dim=0)
            frame = frame_window(image.shape[-2:], spacing, self.geometry["full_extent_mm"],
                                 self.geometry["full_size"])
            area = int(resample(heart.float()[None], frame, nearest=True)[0].sum())
            self._cases[case_id] = {"record": record, "image": image, "label": label,
                                    "spacing": spacing, "centre": mask_centre(heart),
                                    "frame_area_px": area}
        return self._cases[case_id]


def cohort_ids(cohort: str, fold: int, assignment) -> list[str]:
    if cohort == "oof":
        split = fold_split(fold)
        return split["heldout_emidec"] + split["heldout_myops"]
    return list(assignment["emidec_test"])


def area_range(fold: int, store: CaseStore) -> tuple[float, float]:
    """Pre-registered plausibility range: [0.5 min, 2 max] of fold-train GT areas."""
    split = fold_split(fold)
    areas = [store.get(c)["frame_area_px"] for c in split["train_emidec"] + split["train_myops"]]
    return 0.5 * min(areas), 2.0 * max(areas)


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #

def command_train(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config, context, geometry, index, _ = setup(args)
    config.train.train_controls = False
    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    folds = [int(f) for f in args.folds.split(",")]
    started = time.perf_counter()
    try:
        for fold in folds:
            todo = [s for s in seeds_of(args)
                    if not (out / f"fold_{fold}" / f"crop_seed{s}.pt").exists()]
            if not todo:
                logger.event(f"[fold {fold}] all seeds present, skipped", fold=fold, kind="skip")
                continue
            split = fold_split(fold)
            records = [index[c] for c in split["train_emidec"] + split["train_myops"]]
            cache = build_physical_cache(records, context.device, geometry["roi_extent_mm"],
                                         geometry["roi_size"], geometry["full_extent_mm"],
                                         geometry["full_size"], geometry["percentile"])
            for seed in todo:
                prefix = f"[fold {fold} seed {seed}] "
                config.seed = seed
                seed_everything(seed)               # CropNet initialisation
                net = CropNet(tuple(config.model.crop_channels))
                writer = AsyncWriter()
                directory = out / f"fold_{fold}" / "checkpoints" / f"seed{seed}"
                factory = lambda stage, d=directory: StageCheckpointer(  # noqa: E731
                    d, stage, stop, writer, args.checkpoint_every)
                trainer = Trainer({"crop": net}, config, context, None, checkpoints=factory,
                                  logger=logger, log_prefix=prefix)
                result = trainer.train_cropnet(cache)
                writer.flush()
                torch.save(net.state_dict(), out / f"fold_{fold}" / f"crop_seed{seed}.pt")
                logger.event(f"{prefix}saved, {result.seconds:.0f} s, final loss "
                             f"{result.history[-1]:.4f}", fold=fold, seed=seed, kind="saved",
                             seconds=result.seconds)
                if stop.requested():
                    raise StopRequested("stop requested")
            del cache
            torch.cuda.empty_cache()
    except StopRequested as reason:
        logger.event(f"stopped cleanly ({reason}); resume with the same command", kind="stopped")
    else:
        logger.event(f"train finished in {time.perf_counter() - started:.0f} s", kind="done")
    stop.uninstall()
    logger.close()


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #

def source_to_frame(frame, point) -> tuple[float, float]:
    """Inverse of ``window_to_source``: source pixel -> frame pixel."""
    scale_y, scale_x = frame.scale()
    half = (frame.size - 1) / 2.0
    return ((point[0] - frame.centre_y) / scale_y + half,
            (point[1] - frame.centre_x) / scale_x + half)


def probe_case(case, detectors: dict[str, list], myo_net, area_px, geometry) -> list[dict]:
    rows = []
    image, spacing = case["image"], case["spacing"]
    for detector, nets in detectors.items():
        probability = detector_probability(image, spacing, nets, geometry["full_extent_mm"],
                                           geometry["full_size"], geometry["percentile"])
        frame, prob = probability
        stack_max = prob.amax(dim=0)
        gy, gx = (int(round(v)) for v in source_to_frame(frame, case["centre"]))
        inside = 0 <= gy < stack_max.shape[0] and 0 <= gx < stack_max.shape[1]
        gt_prob = float(stack_max[gy, gx]) if inside else 0.0
        for rule in RULES:
            centre, info = locate(image, spacing, nets, rule, myo_net, area_px,
                                  full_extent_mm=geometry["full_extent_mm"],
                                  full_size=geometry["full_size"],
                                  roi_extent_mm=geometry["roi_extent_mm"],
                                  roi_size=geometry["roi_size"],
                                  percentile=geometry["percentile"], probability=probability)
            rows.append({"detector": detector, "rule": rule,
                         "error_mm": centre_error_mm(centre, case["centre"], spacing),
                         "n_components": info["n_components"], "fallback": info["fallback"],
                         "chosen_area_px": info.get("chosen_area_px"),
                         "gt_centre_prob": gt_prob,
                         "centre_y": centre[0], "centre_x": centre[1]})
    return rows


def command_probe(args) -> None:
    out = Path(args.out)
    config, context, geometry, index, assignment = setup(args)
    device = context.device
    store = CaseStore(index, geometry, device)
    folds = [int(f) for f in args.folds.split(",")]
    rows = []
    started = time.perf_counter()
    all_fold_nets = ([load_crop(CV / f"fold_{k}" / "models" / "crop.pt", config, device)
                      for k in range(5)] if args.cohort == "test" else None)
    for fold in folds:
        nets = fold_detectors(fold, out, seeds_of(args), config, device)
        cascade = fold_cascade(fold, config, device)
        area_px = area_range(fold, store)
        detectors = {f"s{seed}": [net] for seed, net in nets.items()}
        if len(nets) > 1:
            detectors[f"ens{len(nets)}"] = list(nets.values())
        if all_fold_nets is not None:
            detectors["fold5"] = all_fold_nets
        for case_id in cohort_ids(args.cohort, fold, assignment):
            case = store.get(case_id)
            # sanity: 'peak' here must be the production path with rule='peak'
            # (its equality with the pre-2026-09-23 code is tests/test_localize.py)
            reference = locate_heart(case["image"], case["spacing"], nets[ORIGINAL_SEED],
                                     geometry["full_extent_mm"], geometry["full_size"], 0.5,
                                     geometry["percentile"], rule="peak")
            for row in probe_case(case, detectors, cascade["myo"], area_px, geometry):
                if row["detector"] == f"s{ORIGINAL_SEED}" and row["rule"] == "peak":
                    gap = max(abs(row["centre_y"] - reference[0]),
                              abs(row["centre_x"] - reference[1]))
                    if gap > 1e-3:
                        raise AssertionError(f"peak != locate_heart for {case_id}: {gap}")
                row.update({"fold": fold, "cohort": args.cohort,
                            "dataset": case["record"].dataset, "case_id": case_id,
                            "gt_frame_area_px": case["frame_area_px"],
                            "area_low": area_px[0], "area_high": area_px[1]})
                rows.append(row)
        print(f"fold {fold}: {len(detectors)} detectors, "
              f"{time.perf_counter() - started:.0f} s", flush=True)
    frame = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"probe_{args.cohort}.csv", index=False)
    print(f"probe {args.cohort}: {len(frame)} rows in {time.perf_counter() - started:.0f} s")


# --------------------------------------------------------------------------- #
# cascade (detector -> segmentation, and the oracle)
# --------------------------------------------------------------------------- #

def score_case(case, models, thresholds, centre, geometry) -> dict:
    prediction = predict_volume_physical(case["image"], case["spacing"], models, "fib",
                                         geometry["roi_extent_mm"], geometry["roi_size"],
                                         geometry["full_extent_mm"], geometry["full_size"],
                                         geometry["percentile"], centre)
    volume = lambda t: t.permute(1, 2, 0).contiguous()  # noqa: E731
    myo = volume(prediction.myocardium >= thresholds["myo"])
    scar = volume(prediction.scar >= thresholds["scar"])
    gt_myo, gt_scar = decode_label(case["label"], case["record"].dataset)
    gt_myo, gt_scar = volume(gt_myo), volume(gt_scar)
    physical = case["spacing"]           # (y, x, slice) -- as in the CV scoring
    return {"dice_myo": dice(myo, gt_myo), "hd95_myo": hd95(myo, gt_myo, physical),
            "dice_scar": dice(scar, gt_scar), "has_scar": bool(gt_scar.any())}


def command_cascade(args) -> None:
    out = Path(args.out)
    config, context, geometry, index, assignment = setup(args)
    device = context.device
    store = CaseStore(index, geometry, device)
    pairs = [p.split(":") for p in args.pairs.split(",")]       # detector:rule
    folds = [int(f) for f in args.folds.split(",")]
    all_fold_nets = [load_crop(CV / f"fold_{k}" / "models" / "crop.pt", config, device)
                     for k in range(5)]
    rows = []
    started = time.perf_counter()
    for fold in folds:
        nets = fold_detectors(fold, out, seeds_of(args), config, device)
        models = fold_cascade(fold, config, device)
        thresholds = json.loads((CV / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        area_px = area_range(fold, store)
        for case_id in cohort_ids(args.cohort, fold, assignment):
            case = store.get(case_id)
            base = {"fold": fold, "cohort": args.cohort, "dataset": case["record"].dataset,
                    "case_id": case_id}
            oracle = score_case(case, models, thresholds, case["centre"], geometry)
            rows.append({**base, "detector": "oracle", "rule": "oracle", "error_mm": 0.0,
                         **oracle})
            for detector, rule in pairs:
                if detector.startswith("s"):
                    chosen = [nets[int(detector[1:])]]
                elif detector.startswith("ens"):
                    chosen = list(nets.values())
                elif detector == "fold5":
                    chosen = all_fold_nets
                else:
                    raise ValueError(detector)
                centre, _ = locate(case["image"], case["spacing"], chosen, rule, models["myo"],
                                   area_px, full_extent_mm=geometry["full_extent_mm"],
                                   full_size=geometry["full_size"],
                                   roi_extent_mm=geometry["roi_extent_mm"],
                                   roi_size=geometry["roi_size"],
                                   percentile=geometry["percentile"])
                result = score_case(case, models, thresholds, centre, geometry)
                rows.append({**base, "detector": detector, "rule": rule,
                             "error_mm": centre_error_mm(centre, case["centre"],
                                                         case["spacing"]), **result})
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"cascade_{args.cohort}.csv", index=False)
    print(f"cascade {args.cohort}: {len(frame)} rows in {time.perf_counter() - started:.0f} s")


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #

def centre_table(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["kind"] = np.where(frame.detector.str.startswith("s"), "single", frame.detector)
    groups = frame.groupby(["kind", "rule", "dataset"], sort=False)
    table = groups.agg(n=("error_mm", "size"),
                       gross=("error_mm", lambda e: int((e > GROSS_MM).sum())),
                       median_mm=("error_mm", "median"),
                       p90_mm=("error_mm", lambda e: float(np.quantile(e, 0.9))),
                       mean_mm=("error_mm", "mean"),
                       max_mm=("error_mm", "max"))
    return table.round(2)


def command_summary(args) -> None:
    out = Path(args.out)
    probe = out / f"probe_{args.cohort}.csv"
    if probe.exists():
        frame = pd.read_csv(probe)
        table = centre_table(frame)
        print(f"== centre error, cohort {args.cohort} (gross = > {GROSS_MM:.0f} mm) ==")
        print(table.to_string())
        table.to_csv(out / f"centre_{args.cohort}.csv")
        single = frame[frame.detector.str.startswith("s")]
        per_seed = (single.assign(gross=single.error_mm > GROSS_MM)
                    .groupby(["rule", "detector"]).gross.sum().unstack())
        print("\n== gross misses per seed (all datasets) ==")
        print(per_seed.to_string())
    cascade = out / f"cascade_{args.cohort}.csv"
    if cascade.exists():
        frame = pd.read_csv(cascade)
        table = frame.groupby(["detector", "rule", "dataset"], sort=False).agg(
            n=("dice_myo", "size"), dice_myo=("dice_myo", "mean"),
            hd95_myo=("hd95_myo", "mean"),
            dice_scar_path=("dice_scar", lambda s: s[frame.loc[s.index, "has_scar"]].mean()),
            gross=("error_mm", lambda e: int((e > GROSS_MM).sum())),
            hd95_gt20=("hd95_myo", lambda h: int((h > 20).sum()))).round(4)
        print(f"\n== cascade, cohort {args.cohort} ==")
        print(table.to_string())
        table.to_csv(out / f"cascade_table_{args.cohort}.csv")



# --------------------------------------------------------------------------- #
# fixed-split runs (outputs/runs/<name>): the rule applied to other detectors
# --------------------------------------------------------------------------- #

def read_manifest(path) -> dict:
    frame = pd.read_csv(path)
    return dict(zip(frame.case_id, frame.split))


def command_runs(args) -> None:
    """``peak`` vs ``freq`` vs oracle on detectors of the fixed-split runs.

    The rule was fixed on the CV out-of-fold patients (JOURNAL); here it is only
    applied.  Cohorts: the fixed validation split and the fixed test split.
    """
    out = Path(args.out)
    config, context, geometry, index, _ = setup(args)
    device = context.device
    store = CaseStore(index, geometry, device)
    emidec_split = read_manifest(config.data.split_manifest)
    myops_split = read_manifest("data/myops_split_seed2026.csv")
    split_of = lambda c: emidec_split.get(c) or myops_split.get(c)  # noqa: E731
    rows = []
    started = time.perf_counter()
    for run in args.runs.split(","):
        run_dir = Path("outputs/runs") / run
        manifest = json.loads((run_dir / "results" / "run_manifest.json").read_text("utf-8"))
        model_config = manifest["config"]["model"]
        models = build_models(model_config["channels"], model_config["cbam_reduction"],
                              model_config["num_classes"], model_config["pde_steps"],
                              model_config["crop_channels"])
        for key in ("crop", "myo", "scar"):
            models[key].load_state_dict(torch.load(run_dir / "models" / f"{key}.pt",
                                                   map_location="cpu", weights_only=True))
            models[key].to(device).eval()
        thresholds = json.loads((run_dir / "results" /
                                 "thresholds_validation_pathology_sensitive.json")
                                .read_text("utf-8"))["FibroSegNet"]
        for case_id in sorted(index):
            split = split_of(case_id)
            if split not in ("val", "test"):
                continue
            case = store.get(case_id)
            base = {"run": run, "split": split, "dataset": case["record"].dataset,
                    "case_id": case_id}
            rows.append({**base, "rule": "oracle", "error_mm": 0.0,
                         **score_case(case, models, thresholds, case["centre"], geometry)})
            for rule in ("peak", "freq"):
                centre, info = locate(case["image"], case["spacing"], [models["crop"]], rule,
                                      full_extent_mm=geometry["full_extent_mm"],
                                      full_size=geometry["full_size"],
                                      percentile=geometry["percentile"])
                rows.append({**base, "rule": rule,
                             "error_mm": centre_error_mm(centre, case["centre"],
                                                         case["spacing"]),
                             "n_components": info["n_components"],
                             **score_case(case, models, thresholds, centre, geometry)})
        print(f"{run}: {time.perf_counter() - started:.0f} s", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "fixed_runs.csv", index=False)
    table = frame.groupby(["run", "split", "dataset", "rule"], sort=False).agg(
        n=("dice_myo", "size"), dice_myo=("dice_myo", "mean"), hd95_myo=("hd95_myo", "mean"),
        dice_scar_path=("dice_scar", lambda s: s[frame.loc[s.index, "has_scar"]].mean()),
        gross=("error_mm", lambda e: int((e > GROSS_MM).sum())),
        median_mm=("error_mm", "median"), max_mm=("error_mm", "max")).round(4)
    print(table.to_string())
    table.to_csv(out / "fixed_runs_table.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "probe", "cascade", "summary", "runs"))
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--out", default="outputs/detector")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--seeds", default="2027,2028,2029")
    parser.add_argument("--cohort", choices=("oof", "test"), default="oof")
    parser.add_argument("--pairs", default="s2026:peak",
                        help="cascade: comma-separated detector:rule, e.g. s2026:peak,ens4:mass")
    parser.add_argument("--runs", default="joint_physical,joint_noreflow")
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    args = parser.parse_args()
    {"train": command_train, "probe": command_probe, "cascade": command_cascade,
     "summary": command_summary, "runs": command_runs}[args.command](args)


if __name__ == "__main__":
    main()
