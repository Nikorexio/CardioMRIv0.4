"""Stage 5g: 3D refinement stage after the 2D cascade (``cardiomri_gpu/refine3d.py``).

Pre-registration: JOURNAL.md, "этап 5g — 3D-стадия уточнения рубца; ПРЕДРЕГИСТРАЦИЯ".

``maps``      inputs [LGE, p_myo, p_scar, u] on the ROI grid of the 84 outer-training patients of every fold, each
              predicted by the stage-5c inner cascade that did not see it (``cv_nested_s2026``); ROI from detector v2.
``train``     one ScarRefine3D per (fold, 3D seed): 73 training patients, threshold on the 11 validation patients.
``evaluate``  held-out patients through 2D cascade(s) -> 3D -> original geometry (``describe_case`` predictor);
              variant A = 2D input from ``cv_nocmr_s2026``, variant B = mean of the three ``cv_nocmr_s*``.
``compare``   paired comparisons (see the pre-registration).

Interruptible: Ctrl+C or ``outputs/v4/refine3d/STOP``; the same command resumes.

    python -I scripts/v4_refine3d.py maps
    python -I scripts/v4_refine3d.py train --folds 0 --rseeds 0 --epochs 20 --tag pilot
    python -I scripts/v4_refine3d.py train
    python -I scripts/v4_refine3d.py evaluate --variant A
    python -I scripts/v4_refine3d.py compare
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

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import class_target, load_case, manifest_records, set_pad_mode, window_scale  # noqa: E402
from cardiomri_gpu.geometry import centred_window, resample  # noqa: E402
from cardiomri_gpu.inference import VolumePrediction, locate_heart, restore_physical, scar_pass  # noqa: E402
from cardiomri_gpu.metrics import dice as mask_dice, hd95 as mask_hd95  # noqa: E402
from cardiomri_gpu.refine3d import ScarRefine3D, augment_volume, refine_loss  # noqa: E402
from cardiomri_gpu.scar_classifier import describe_case  # noqa: E402
from v4_cv import LGE, MANIFEST, PAD_MODE, ROI_RULE, detector  # noqa: E402
from v4_nested_thresholds import load_cascade  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "refine3d"
NESTED = V4 / "cv_nested_s2026"
SEEDS = (2026, 2027, 2028)
GRID = np.arange(0.05, 0.95 + 1e-9, 0.025, dtype=np.float32)


class Stop:
    def __init__(self) -> None:
        self.flag = OUT / "STOP"

    def requested(self) -> bool:
        return self.flag.exists()


def setup(device: str):
    set_pad_mode(PAD_MODE)
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": ROI_RULE, "myo_mode": "myosegnet"}
    return config, geometry, torch.device(device)


@torch.no_grad()
def cascade_maps(image, spacing, members, centre, geometry):
    """2D cascade(s) on the ROI grid: window and ``(4, S, H, W)`` = [LGE, p_myo, p_scar, u] (mean over members)."""
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    window = centred_window(centre[0], centre[1], spacing[:2], geometry["roi_extent_mm"], geometry["roi_size"])
    roi = window_scale(image, window, geometry["percentile"]).unsqueeze(1)
    myo = scar = unc = 0.0
    for m in members:
        p_myo = torch.softmax(m["myo"].eval()(roi).float(), dim=1)[:, 1:2]
        out = scar_pass(m["scar"], roi, p_myo, window.pitch_mm, "myosegnet")
        myo = myo + p_myo
        scar = scar + out["probs"][:, 2:].sum(dim=1, keepdim=True).float()
        unc = unc + out["uncertainty"].float()
    n = float(len(members))
    x = torch.cat([roi, myo / n, scar / n, unc / n], dim=1)          # (S, 4, H, W)
    return window, x.permute(1, 0, 2, 3).contiguous()


def centre_of(image, spacing, crop, geometry):
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    return locate_heart(image, spacing, crop, geometry["full_extent_mm"], geometry["full_size"], 0.5,
                        geometry["percentile"], ROI_RULE)


# --------------------------------------------------------------------------- #
def command_maps(args) -> None:
    config, geometry, device = setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for fold in range(5):
        path = OUT / "maps" / f"fold_{fold}.pt"
        if path.exists():
            continue
        split = json.loads((NESTED / f"fold_{fold}" / "split.json").read_text(encoding="utf-8"))
        outer, parts = split["outer_split"], split["inner_parts"]
        assert sorted(c for p in parts for c in p) == sorted(outer["train"] + outer["val"])
        assert not set(outer["heldout"]) & set(outer["train"] + outer["val"])
        crop = detector(fold, config, device)
        val = set(outer["val"])
        items = []
        for j, part in enumerate(parts):
            members = [load_cascade(NESTED / f"fold_{fold}" / f"inner_{j}" / "models", config, device)]
            for case_id in part:
                record = index[case_id]
                image, label, spacing = load_case(record, device)
                window, x = cascade_maps(image, spacing, members, centre_of(image, spacing, crop, geometry), geometry)
                y = resample(class_target(label, record.dataset).float(), window, nearest=True) >= 2
                items.append({"case_id": case_id, "dataset": record.dataset, "inner": j,
                              "group": "val" if case_id in val else "train",
                              "x": x.half().cpu(), "y": y.to(torch.uint8).cpu()})
        torch.save(items, path)
        print(f"maps fold {fold}: {len(items)} patients, {time.perf_counter() - started:.0f} s", flush=True)


# --------------------------------------------------------------------------- #
def scar_threshold(probs: list[torch.Tensor], truths: list[torch.Tensor], case_ids: list[str]) -> dict:
    """``tune_thresholds`` rule for the scar on the ROI grid: Dice of Case_P, then fewer Case_N with scar, then ~0.5."""
    grid = torch.tensor(GRID).view(-1, 1)
    dice, fp = [], []
    for p, t in zip(probs, truths):
        pred = p.flatten().unsqueeze(0) >= grid
        t = t.flatten().bool().unsqueeze(0)
        inter = (pred & t).sum(1).double()
        total = pred.sum(1).double() + t.sum().double()
        dice.append(torch.where(total == 0, torch.ones_like(inter), (2 * inter + 1e-8) / (total + 1e-8)))
        fp.append(pred.any(1).double())
    dice, fp = torch.stack(dice), torch.stack(fp)
    up = [c.upper() for c in case_ids]
    path = torch.tensor([c.startswith("CASE_P") for c in up])
    norm = torch.tensor([c.startswith("CASE_N") for c in up])
    score = dice[path].mean(0) if path.any() else torch.zeros(len(GRID), dtype=torch.float64)
    false = fp[norm].mean(0) if norm.any() else torch.zeros(len(GRID), dtype=torch.float64)
    rank = score - 1e-6 * false - 1e-9 * torch.tensor(np.abs(GRID - 0.5), dtype=torch.float64)
    best = int(torch.argmax(rank))
    return {"scar": float(GRID[best]), "val_dice_scar_pathological": float(score[best]),
            "val_normal_fp": float(false[best]), "n_val": len(case_ids), "n_val_pathological": int(path.sum())}


def train_one(fold: int, rseed: int, epochs: int, folder: Path, device, stop: Stop, log) -> bool:
    """Returns True when finished (False: stopped, resume later)."""
    items = torch.load(OUT / "maps" / f"fold_{fold}.pt", weights_only=False)
    train = [it for it in items if it["group"] == "train"]
    val = [it for it in items if it["group"] == "val"]
    assert len(train) == 73 and len(val) == 11, (len(train), len(val))
    folder.mkdir(parents=True, exist_ok=True)
    seed = 3000 + 10 * fold + rseed
    torch.manual_seed(seed)
    net = ScarRefine3D().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    start, history = 0, []
    snap = folder / "checkpoint.pt"
    if snap.exists():
        state = torch.load(snap, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); generator.set_state(state["generator"])
        start, history = state["epoch"], state["history"]
    xs = [it["x"].to(device) for it in train]
    ys = [it["y"].to(device) for it in train]
    t0 = time.perf_counter()
    for epoch in range(start, epochs):
        net.train()
        running = 0.0
        for i in torch.randperm(len(xs), generator=generator).tolist():
            x, y = augment_volume(xs[i].float(), ys[i], generator)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = net(x.unsqueeze(0))
            loss = refine_loss(logit.float(), y.unsqueeze(0).unsqueeze(0))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        scheduler.step()
        history.append(running / len(xs))
        done = epoch + 1
        if done % 10 == 0 or done == epochs:
            log(f"[fold {fold} r{rseed}] epoch {done}/{epochs} loss {history[-1]:.4f} "
                f"({(time.perf_counter() - t0) / (done - start):.1f} s/epoch)")
        if done % 25 == 0 or done == epochs or stop.requested():
            torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "generator": generator.get_state(),
                        "epoch": done, "history": history}, snap)
        if stop.requested() and done < epochs:
            log(f"[fold {fold} r{rseed}] stopped at epoch {done}")
            return False
    torch.save(net.state_dict(), folder / "refine3d.pt")
    net.eval()
    probs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for it in val:
            probs.append(torch.sigmoid(net(it["x"].to(device).float().unsqueeze(0)).float())[0, 0].cpu())
    base = [it["x"][2].float() for it in val]
    tuned = scar_threshold(probs, [it["y"] for it in val], [it["case_id"] for it in val])
    tuned["val_dice_scar_pathological_2d_input"] = scar_threshold(base, [it["y"] for it in val],
                                                                  [it["case_id"] for it in val])
    tuned["seconds"] = time.perf_counter() - t0
    tuned["history_last"] = history[-5:]
    atomic_write_json(tuned, folder / "threshold.json")
    log(f"[fold {fold} r{rseed}] threshold {tuned['scar']:.3f}: val Dice path {tuned['val_dice_scar_pathological']:.4f}"
        f" (2D input {tuned['val_dice_scar_pathological_2d_input']['val_dice_scar_pathological']:.4f})")
    return True


def command_train(args) -> None:
    _, _, device = setup(args.device)
    stop = Stop()
    run = OUT / (args.tag or "s2026")
    run.mkdir(parents=True, exist_ok=True)
    logfile = open(run / "train.log", "a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()
    folds = [int(f) for f in args.folds.split(",")]
    rseeds = [int(r) for r in args.rseeds.split(",")]
    for fold in folds:
        for r in rseeds:
            folder = run / f"fold_{fold}" / f"r{r}"
            if (folder / "threshold.json").exists():
                continue
            if not train_one(fold, r, args.epochs, folder, device, stop, log):
                return


# --------------------------------------------------------------------------- #
def command_evaluate(args) -> None:
    config, geometry, device = setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    run = OUT / (args.tag or "s2026")
    sources = ["cv_nocmr_s2026"] if args.variant == "A" else [f"cv_nocmr_s{s}" for s in SEEDS]
    rseeds = [int(r) for r in args.rseeds.split(",")]
    for r in rseeds:
        out = run / f"eval_{args.variant}" / f"r{r}"
        if (out / "patients_oof.csv").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        patients, components = [], []
        for fold in range(5):
            members = [load_cascade(V4 / s / f"fold_{fold}" / "models", config, device) for s in sources]
            myo_t = float(np.mean([json.loads((V4 / s / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))["myo"]
                                   for s in sources]))
            folder = run / f"fold_{fold}" / f"r{r}"
            net = ScarRefine3D().to(device)
            net.load_state_dict(torch.load(folder / "refine3d.pt", map_location="cpu", weights_only=True))
            net.eval()
            thr = {"myo": myo_t, "scar": json.loads((folder / "threshold.json").read_text("utf-8"))["scar"]}
            crop = detector(fold, config, device)

            @torch.no_grad()
            def predictor(image, spacing, centre, members=members, net=net):
                window, x = cascade_maps(image, spacing, members, centre, geometry)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prob = torch.sigmoid(net(x.unsqueeze(0)).float())[0]           # (1, S, H, W)
                shape = tuple(image.shape[-2:])
                as_slices = lambda t: t.permute(1, 0, 2, 3)                          # noqa: E731 (S, 1, H, W)
                return VolumePrediction(restore_physical(as_slices(x[1:2]), window, shape)[:, 0],
                                        restore_physical(as_slices(prob), window, shape)[:, 0],
                                        restore_physical(as_slices(x[3:4]), window, shape)[:, 0])
            split = json.loads((V4 / sources[0] / f"fold_{fold}" / "split.json").read_text("utf-8"))
            for case_id in split["heldout"]:
                patient, rows, masks = describe_case(index[case_id], {"crop": crop}, thr, geometry, device,
                                                     predictor=predictor, return_masks=True)
                scar = masks["labels"] > 0
                gt = masks["gt_scar"]
                spacing = tuple(float(s) for s in masks["spacing"])
                as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
                patients.append({**patient, "fold": fold, "dice_scar": mask_dice(as_t(scar), as_t(gt)),
                                 "hd95_scar": (mask_hd95(as_t(scar), as_t(gt), spacing)
                                               if gt.any() and scar.any() else float("nan")),
                                 "scar_pred_nonempty": bool(scar.any())})
                components.extend({**row, "fold": fold} for row in rows)
            print(f"eval {args.variant} r{r} fold {fold}", flush=True)
        pd.DataFrame(patients).to_csv(out / "patients_oof.csv", index=False)
        pd.DataFrame(components).to_csv(out / "components_oof.csv", index=False)


# --------------------------------------------------------------------------- #
def refined_table(folder: Path) -> pd.DataFrame:
    """One 3D seed: per patient raw metrics + scar Dice after L2 refitted on its EMIDEC + MyoPS components."""
    import scar_classifier as sc
    from cardiomri_gpu.scar_classifier import FEATURES, patient_dice
    from v4_scar_filter import outer_keep
    sc.COLUMNS = list(FEATURES)
    p = pd.read_csv(folder / "patients_oof.csv")
    c = pd.read_csv(folder / "components_oof.csv")
    p = p[p.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    c = c[c.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    keep, _ = outer_keep(c, p, "l2_A")
    assert np.abs(patient_dice(c, p, np.ones(len(c), bool)) - p.dice_scar.to_numpy()).max() < 1e-6
    p["dice_l2"] = patient_dice(c, p, keep)
    return p


def averaged(frames: list[pd.DataFrame], l2: bool) -> pd.DataFrame:
    """Mean over the 3D seeds; ``l2`` picks the filtered scar Dice as ``dice_l2`` (else the raw one)."""
    rows = []
    for f in frames:
        f = f.assign(dice_l2=f.dice_l2 if l2 else f.dice_scar, lost=lambda d: d.has_true_scar & (d.dice_l2 < 1e-6),
                     fp_l2=lambda d: ~d.has_true_scar & (d.dice_l2 < 0.5))
        rows.append(f)
    cols = ["dice_myo", "hd95_myo", "dice_scar", "hd95_scar", "scar_pred_nonempty", "dice_l2", "lost", "fp_l2"]
    return (pd.concat(rows).groupby(["dataset", "case_id", "has_true_scar"])[cols].mean().reset_index())


def command_compare(args) -> None:
    import v4_ensemble_oof as e
    run = OUT / (args.tag or "s2026")
    rseeds = [int(r) for r in args.rseeds.split(",")]
    a = [refined_table(run / "eval_A" / f"r{r}") for r in rseeds]
    tables = {"3d_A": averaged(a, l2=False), "3d_A+L2": averaged(a, l2=True)}
    # reference: 2D seed 2026 single model, raw and with its stage-5 filter (nocmr+l2_A, seed 2026)
    raw = pd.read_csv(V4 / "cv_nocmr_s2026" / "oof_scores.csv")
    raw = raw[raw.dataset.isin(["EMIDEC", "MyoPS"])].assign(has_true_scar=lambda d: d.case_group == "pathological")
    fil = pd.read_csv(V4 / "scar_filter" / "nocmr_patient_dice.csv")
    fil = fil[(fil.method == "nocmr+l2_A") & (fil.seed == 2026)][["case_id", "dice"]]
    ref = raw.merge(fil, on="case_id")
    base = ref[["dataset", "case_id", "has_true_scar", "dice_myo", "hd95_myo", "dice_scar", "hd95_scar",
                "scar_pred_nonempty"]].copy()
    tables["2d_s2026+L2"] = base.assign(dice_l2=ref.dice.to_numpy())
    tables["2d_s2026_raw"] = base.assign(dice_l2=ref.dice_scar.to_numpy())
    for t in ("2d_s2026+L2", "2d_s2026_raw"):
        tables[t] = tables[t].assign(lost=lambda d: d.has_true_scar & (d.dice_l2 < 1e-6),
                                     fp_l2=lambda d: ~d.has_true_scar & (d.dice_l2 < 0.5))
    if (run / "eval_B").exists():
        b = [refined_table(run / "eval_B" / f"r{r}") for r in rseeds]
        tables["3d_B"] = averaged(b, l2=False)
        tables["3d_B+L2"] = averaged(b, l2=True)
        ens = e.ensemble_table("ens3")
        tables["ens3+L2"] = ens[ens.dataset.isin(["EMIDEC", "MyoPS"])]
        tables["ens3_raw"] = tables["ens3+L2"].assign(dice_l2=lambda d: d.dice_scar,
                                                      lost=lambda d: d.has_true_scar & (d.dice_scar < 1e-6),
                                                      fp_l2=lambda d: ~d.has_true_scar & (d.dice_scar < 0.5))
    pairs = [("3d_A", "2d_s2026+L2"), ("3d_A", "2d_s2026_raw"), ("3d_A+L2", "2d_s2026+L2")]
    if "3d_B" in tables:
        pairs += [("3d_B", "ens3+L2"), ("3d_B+L2", "ens3+L2"), ("3d_B", "ens3_raw")]
    result = {"rseeds": rseeds, "means": {}, "paired": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]), ("MyoPS", ["MyoPS"])):
        sub = {n: t[t.dataset.isin(datasets)] for n, t in tables.items()}
        result["means"][cohort] = {n: e.summary(t) for n, t in sub.items()}
        for x, y in pairs:
            result["paired"][f"{cohort}: {x} - {y}"] = e.paired(sub[x], sub[y])
    assert result["paired"]["EMIDEC+MyoPS: 3d_A - 2d_s2026+L2"]["n"] == 105
    atomic_write_json(result, run / "compare.json")
    print(json.dumps(result, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("maps", "train", "evaluate", "compare"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--rseeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--tag", default=None, help="run folder under outputs/v4/refine3d (default s2026)")
    parser.add_argument("--variant", default="A", choices=("A", "B"))
    args = parser.parse_args()
    {"maps": command_maps, "train": command_train, "evaluate": command_evaluate,
     "compare": command_compare}[args.command](args)


if __name__ == "__main__":
    main()
