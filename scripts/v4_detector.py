"""Stage 2 (PLAN.md): heart detector v2 -- CropNet trained on all six training pools with the
pre-crop simulation, evaluated against the v1 detectors on the same folds.

Pre-registration: JOURNAL.md, "2026-10-16 (этап 2 — детектор v2; ПРЕДРЕГИСТРАЦИЯ до обучения)".

Sub-commands (output under ``--out``, default ``outputs/v4/detector``):

``train``    one CropNet per fold on roles cv + aux of fold != k.  Interruptible (Ctrl+C or
             ``<out>/STOP``); the same command resumes from the last checkpoint.
``preview``  a montage of pre-crop-augmented training frames (visual check, no training).
``probe``    centre error of v2 and v1 (rule ``freq``) on the out-of-fold cases of every set, and
             of the 5-fold ensembles on Karim.
``cascade``  v1 fold cascade on OOF EMIDEC + MyoPS with the ROI centre from v1 and from v2.
``summary``  tables + JSON from the CSVs.

    python -I scripts/v4_detector.py train
    python -I scripts/v4_detector.py probe
    python -I scripts/v4_detector.py cascade
    python -I scripts/v4_detector.py summary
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
from cardiomri_gpu import paths  # noqa: E402

from cardiomri_gpu.checkpoint import AsyncWriter, StageCheckpointer, StopController, StopRequested  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.datasets import (CaseRecord, build_physical_cache, decode_label,  # noqa: E402
                                    heart_mask, load_case, manifest_records, set_pad_mode)
from cardiomri_gpu.determinism import RunContext, seed_everything  # noqa: E402
from cardiomri_gpu.engine import Trainer  # noqa: E402
from cardiomri_gpu.geometry import frame_window, mask_centre  # noqa: E402
from cardiomri_gpu.inference import predict_cascade  # noqa: E402
from cardiomri_gpu.localize import centre_error_mm, locate  # noqa: E402
from cardiomri_gpu.metrics import dice, hd95  # noqa: E402
from cardiomri_gpu.models import CropNet, build_models  # noqa: E402
from cardiomri_gpu.precrop import PreCrop, frame_image_box  # noqa: E402
from cardiomri_gpu.runlog import RunLogger  # noqa: E402

MANIFEST = ROOT / "data/v4_manifest.csv"
CONFIG = ROOT / "configs/joint_physical.yaml"
V1_CV = paths.get("v032_root") / "outputs/cv"
V1_FREQ = paths.get("v032_root") / "outputs/cv_freq"
KARIM = paths.get("nnunet_work") / "external/karim"
DATASETS = ("EMIDEC", "MyoPS", "CMR-MULTI-LGE", "ACDC", "Sunnybrook", "CMR-MULTI-CINE")
FULL_FIELD = ("EMIDEC", "MyoPS", "ACDC", "Sunnybrook")
CENTRE_RULE = "component"
ROI_RULE = "freq"
GROSS_MM = 20.0
GEOMETRY = {"roi_extent_mm": 140.0, "roi_size": 192, "full_extent_mm": 360.0, "full_size": 256,
            "percentile": (1.0, 99.0)}


def setup(device: str):
    config = load_config(CONFIG)
    config.train.train_controls = False
    context = RunContext.create(device, config.seed, config.precision, config.strict_determinism)
    return config, context


def pool(fold: int, train: bool) -> list[CaseRecord]:
    records = manifest_records(MANIFEST, roles=("cv", "aux"), datasets=DATASETS)
    return [r for r in records if (r.fold != fold) == train]


def load_crop(path: Path, config, device) -> CropNet:
    net = CropNet(tuple(config.model.crop_channels))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def precrop_for(records, cache, context, seed: int) -> PreCrop:
    boxes, allowed = [], []
    for record, window, shape in zip(records, cache.windows, cache.shapes):
        frame = frame_window(shape, (window.spacing_y, window.spacing_x),
                             GEOMETRY["full_extent_mm"], GEOMETRY["full_size"])
        box = frame_image_box(shape, frame, "cpu")
        count = int((cache.case_index == records.index(record)).sum())
        boxes.append(box.expand(count, 4))
        allowed.append(torch.full((count,), record.dataset in FULL_FIELD, dtype=torch.bool))
    generator = torch.Generator().manual_seed(seed)
    return PreCrop(allowed=torch.cat(allowed), image_box=torch.cat(boxes),
                   pitch_mm=GEOMETRY["full_extent_mm"] / GEOMETRY["full_size"],
                   generator=generator)


def build_cache(records, context):
    return build_physical_cache(records, context.device, GEOMETRY["roi_extent_mm"],
                                GEOMETRY["roi_size"], GEOMETRY["full_extent_mm"],
                                GEOMETRY["full_size"], GEOMETRY["percentile"],
                                centre_rule=CENTRE_RULE)


# --------------------------------------------------------------------------- #
def command_train(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_pad_mode("masked")
    config, context = setup(args.device)
    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    started = time.perf_counter()
    try:
        for fold in [int(f) for f in args.folds.split(",")]:
            target = out / f"fold_{fold}" / "crop.pt"
            if target.exists():
                logger.event(f"[fold {fold}] present, skipped", fold=fold, kind="skip")
                continue
            records = pool(fold, train=True)
            t0 = time.perf_counter()
            cache = build_cache(records, context)
            logger.event(f"[fold {fold}] cache: {len(records)} cases, {cache.full_image.shape[0]} "
                         f"frames, {time.perf_counter() - t0:.0f} s", fold=fold, kind="cache",
                         cases=len(records), frames=int(cache.full_image.shape[0]))
            precrop = precrop_for(records, cache, context, config.seed + fold)
            seed_everything(config.seed)
            net = CropNet(tuple(config.model.crop_channels))
            writer = AsyncWriter()
            directory = out / f"fold_{fold}" / "checkpoints"
            factory = lambda stage, d=directory: StageCheckpointer(  # noqa: E731
                d, stage, stop, writer, args.checkpoint_every)
            trainer = Trainer({"crop": net}, config, context, None, checkpoints=factory,
                              logger=logger, log_prefix=f"[fold {fold}] ")
            result = trainer.train_cropnet(cache, batch_transform=precrop)
            writer.flush()
            torch.save(net.state_dict(), target)
            (out / f"fold_{fold}" / "training.json").write_text(json.dumps({
                "cases": len(records), "frames": int(cache.full_image.shape[0]),
                "seconds": result.seconds, "final_loss": result.history[-1],
                "pad_mode": "masked", "centre_rule": CENTRE_RULE,
                "precrop": {"probability": precrop.probability, "size_mm": precrop.size_mm,
                            "full_field_sets": FULL_FIELD}}, indent=2), encoding="utf-8")
            logger.event(f"[fold {fold}] saved, {result.seconds:.0f} s, loss {result.history[-1]:.4f}",
                         fold=fold, kind="saved", seconds=result.seconds)
            del cache
            torch.cuda.empty_cache()
            if stop.requested():
                raise StopRequested("stop requested")
    except StopRequested as reason:
        logger.event(f"stopped cleanly ({reason}); resume with the same command", kind="stopped")
    else:
        logger.event(f"train finished in {time.perf_counter() - started:.0f} s", kind="done")
    stop.uninstall()
    logger.close()


def command_preview(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_pad_mode("masked")
    config, context = setup(args.device)
    rng = np.random.default_rng(2026)
    records = pool(0, train=True)
    picked = [records[i] for i in sorted(rng.choice(len(records), 24, replace=False))]
    cache = build_cache(picked, context)
    precrop = precrop_for(picked, cache, context, 2026)
    precrop.probability = 1.0
    index = torch.arange(cache.full_image.shape[0], device=context.device)
    has_heart = cache.crop_target.flatten(1).amax(1) > 0
    index = index[has_heart][:: max(1, int(has_heart.sum()) // 12)][:12]
    x, y = cache.full_image[index], cache.crop_target[index]
    out_x, out_y = precrop(x, y, index)
    fig, axes = plt.subplots(2, len(index), figsize=(1.8 * len(index), 4))
    for j in range(len(index)):
        case = picked[int(cache.case_index[index[j]])]
        for row, (img, tgt) in enumerate(((x, y), (out_x, out_y))):
            a = axes[row, j]
            a.imshow(img[j, 0].float().cpu(), cmap="gray", vmin=0, vmax=1)
            a.contour(tgt[j, 0].float().cpu(), levels=[0.5], colors="lime", linewidths=0.5)
            a.axis("off")
        allowed = "предобрезка" if case.dataset in FULL_FIELD else "без изменений"
        axes[0, j].set_title(f"{case.dataset}\n{allowed}", fontsize=6)
    fig.suptitle("Кадр детектора: исходный (сверху) и после симуляции предобрезки (p = 1 для показа)",
                 fontsize=8)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "precrop_preview.png", dpi=130)
    print(out / "precrop_preview.png")


# --------------------------------------------------------------------------- #
def truth_centre(image, label, dataset):
    return mask_centre(heart_mask(label, dataset, CENTRE_RULE).any(dim=0))


def probe_rows(record, nets_by_name, device) -> list[dict]:
    image, label, spacing = load_case(record, device)
    spacing = tuple(float(v) for v in (list(spacing) + [1.0, 1.0, 1.0])[:3])
    truth = truth_centre(image, label, record.dataset)
    rows = []
    for name, (nets, mode) in nets_by_name.items():
        set_pad_mode(mode)
        with torch.no_grad():
            centre, info = locate(image, spacing, nets, ROI_RULE,
                                  full_extent_mm=GEOMETRY["full_extent_mm"],
                                  full_size=GEOMETRY["full_size"],
                                  roi_extent_mm=GEOMETRY["roi_extent_mm"],
                                  roi_size=GEOMETRY["roi_size"], percentile=GEOMETRY["percentile"])
        rows.append({"dataset": record.dataset, "case_id": record.case_id, "detector": name,
                     "error_mm": centre_error_mm(centre, truth, spacing),
                     "n_components": info.get("n_components"), "fallback": info.get("fallback"),
                     "centre_y": centre[0], "centre_x": centre[1]})
    set_pad_mode("zeros")
    return rows


def karim_records() -> list[CaseRecord]:
    return [CaseRecord(p.name.replace(".nii.gz", ""), KARIM / "images" / p.name, p, "external",
                       "CLASSES") for p in sorted((KARIM / "labels").glob("*.nii.gz"))]


def command_probe(args) -> None:
    out = Path(args.out)
    config, context = setup(args.device)
    device = context.device
    rows = []
    started = time.perf_counter()
    for fold in range(5):
        nets = {"v2": ([load_crop(out / f"fold_{fold}" / "crop.pt", config, device)], "masked"),
                "v1": ([load_crop(V1_CV / f"fold_{fold}" / "models" / "crop.pt", config, device)],
                       "zeros")}
        for record in pool(fold, train=False):
            for row in probe_rows(record, nets, device):
                rows.append({**row, "fold": fold, "cohort": "oof"})
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    ensembles = {"v2": ([load_crop(out / f"fold_{k}" / "crop.pt", config, device) for k in range(5)],
                        "masked"),
                 "v1": ([load_crop(V1_CV / f"fold_{k}" / "models" / "crop.pt", config, device)
                         for k in range(5)], "zeros")}
    for record in karim_records():
        for row in probe_rows(record, ensembles, device):
            rows.append({**row, "fold": -1, "cohort": "karim"})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "probe.csv", index=False)
    print(f"probe: {len(frame)} rows, {time.perf_counter() - started:.0f} s")


def v1_cascade(fold: int, config, device) -> dict:
    models = build_models(config.model.channels, config.model.cbam_reduction,
                          config.model.num_classes, config.model.pde_steps,
                          config.model.crop_channels)
    for key in ("myo", "scar"):
        models[key].load_state_dict(torch.load(V1_FREQ / f"fold_{fold}" / "models" / f"{key}.pt",
                                               map_location="cpu", weights_only=True))
        models[key].to(device).eval()
    return {k: models[k] for k in ("myo", "scar")}


def command_cascade(args) -> None:
    out = Path(args.out)
    config, context = setup(args.device)
    device = context.device
    probe = pd.read_csv(out / "probe.csv")
    rows = []
    set_pad_mode("zeros")                      # v1 segmenters: their own preprocessing
    for fold in range(5):
        models = v1_cascade(fold, config, device)
        thresholds = json.loads((V1_FREQ / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        for record in pool(fold, train=False):
            if record.dataset not in ("EMIDEC", "MyoPS"):
                continue
            image, label, spacing = load_case(record, device)
            spacing = tuple(float(v) for v in (list(spacing) + [1.0, 1.0, 1.0])[:3])
            gt_myo, gt_scar = decode_label(label, record.dataset)
            volume = lambda t: t.permute(1, 2, 0).contiguous()  # noqa: E731
            gt_myo, gt_scar = volume(gt_myo), volume(gt_scar)
            for detector in ("v1", "v2"):
                hit = probe[(probe.case_id == record.case_id) & (probe.detector == detector)
                            & (probe.cohort == "oof")].iloc[0]
                with torch.no_grad():
                    pred = predict_cascade(image, spacing, [models],
                                           (float(hit.centre_y), float(hit.centre_x)))
                myo = volume(pred.myocardium >= thresholds["myo"])
                scar = volume(pred.scar >= thresholds["scar"])
                rows.append({"fold": fold, "dataset": record.dataset, "case_id": record.case_id,
                             "detector": detector, "error_mm": float(hit.error_mm),
                             "dice_myo": dice(myo, gt_myo), "hd95_myo": hd95(myo, gt_myo, spacing),
                             "dice_scar": dice(scar, gt_scar), "has_scar": bool(gt_scar.any())})
        print(f"fold {fold} done", flush=True)
    pd.DataFrame(rows).to_csv(out / "cascade.csv", index=False)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), (n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def command_summary(args) -> None:
    out = Path(args.out)
    probe = pd.read_csv(out / "probe.csv")
    probe["gross"] = probe.error_mm > GROSS_MM
    table = (probe.groupby(["cohort", "dataset", "detector"])
             .agg(n=("case_id", "size"), median_mm=("error_mm", "median"),
                  p90_mm=("error_mm", lambda s: s.quantile(0.9)), max_mm=("error_mm", "max"),
                  gross=("gross", "sum"))
             .round(2).reset_index())
    print(table.to_string(index=False))
    summary = {"probe": table.to_dict(orient="records")}
    if (out / "cascade.csv").exists():
        cas = pd.read_csv(out / "cascade.csv")
        wide = cas.pivot_table(index="case_id", columns="detector",
                               values=["dice_myo", "hd95_myo", "dice_scar"])
        result = {}
        for metric in ("dice_myo", "hd95_myo", "dice_scar"):
            d, lo, hi = paired_bootstrap(wide[(metric, "v2")].to_numpy(), wide[(metric, "v1")].to_numpy())
            result[metric] = {"v1": round(float(wide[(metric, "v1")].mean()), 4),
                              "v2": round(float(wide[(metric, "v2")].mean()), 4),
                              "delta_v2_minus_v1": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        print(json.dumps(result, indent=2))
        summary["cascade_v1_emidec_myops_oof"] = result
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    table.to_csv(out / "summary_probe.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["train", "preview", "probe", "cascade", "summary"])
    parser.add_argument("--out", default=str(ROOT / "outputs/v4/detector"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--checkpoint-every", type=int, default=5)
    args = parser.parse_args()
    {"train": command_train, "preview": command_preview, "probe": command_probe,
     "cascade": command_cascade, "summary": command_summary}[args.command](args)


if __name__ == "__main__":
    main()
