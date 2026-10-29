"""Stage 5g-v2: 3D refinement on the 2D probability maps only, epochs and threshold chosen by a nested CV.

Pre-registration: JOURNAL.md, "этап 5g-v2 — переделка 3D-стадии; ПРЕДРЕГИСТРАЦИЯ".

``select``    per outer fold k: 4-fold CV of the 3D network on the 84 outer-training patients (the stage-5c parts);
              every 5 epochs (0..100) the held-in part is predicted -> inner out-of-fold 3D output of all 84 at every
              epoch -> E* and threshold maximise the mean scar Dice over all 84 (normals: empty = 1).  E = 0 is the
              2D input itself.  ``--folds 0`` is the pilot; its gate is printed.
``final``     per fold: 3 networks (seeds) on all 84 for E* epochs (nothing when E* = 0).
``evaluate``  as stage 5g (``--variant A|B``), output under ``outputs/v4/refine3d/v2``.
``compare``   ``v4_refine3d.py compare --tag v2``.

    python -I scripts/v4_refine3d_v2.py select --folds 0
    python -I scripts/v4_refine3d_v2.py select
    python -I scripts/v4_refine3d_v2.py final
    python -I scripts/v4_refine3d_v2.py evaluate --variant A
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

import v4_refine3d as v1  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import manifest_records  # noqa: E402
from cardiomri_gpu.inference import VolumePrediction, restore_physical  # noqa: E402
from cardiomri_gpu.metrics import dice as mask_dice, hd95 as mask_hd95  # noqa: E402
from cardiomri_gpu.refine3d import ScarRefine3D, augment_volume, refine_loss  # noqa: E402
from cardiomri_gpu.scar_classifier import describe_case  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_nested_thresholds import load_cascade  # noqa: E402

RUN = v1.OUT / "v2"
CHANNELS = (8, 16, 32, 64)
MAX_EPOCHS = 100
EVERY = 5
GRID = v1.GRID


def network(device) -> ScarRefine3D:
    return ScarRefine3D(in_channels=3, channels=CHANNELS, scar_channel=1).to(device)


def prob_input(x: torch.Tensor) -> torch.Tensor:
    """[LGE, p_myo, p_scar, u] -> [p_myo, p_scar, u]."""
    return x[1:4]


def patient_dice_grid(prob: torch.Tensor, truth: torch.Tensor) -> np.ndarray:
    """Dice of one patient for every grid threshold (empty prediction and empty truth = 1)."""
    grid = torch.tensor(GRID, device=prob.device).view(-1, 1)
    pred = prob.flatten().unsqueeze(0) >= grid
    t = truth.flatten().bool().unsqueeze(0)
    inter = (pred & t).sum(1).double()
    total = pred.sum(1).double() + t.sum().double()
    return torch.where(total == 0, torch.ones_like(inter), (2 * inter + 1e-8) / (total + 1e-8)).cpu().numpy()


def train(net, xs, ys, epochs: int, seed: int, snapshot=None, every: int = EVERY, stop=None) -> list[float]:
    """Cosine schedule over ``epochs``; ``snapshot(epoch)`` called at epoch 0 and every ``every`` epochs."""
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    generator = torch.Generator().manual_seed(seed)
    history = []
    if snapshot is not None:
        snapshot(0)
    for epoch in range(epochs):
        net.train()
        running = 0.0
        for i in torch.randperm(len(xs), generator=generator).tolist():
            x, y = augment_volume(xs[i], ys[i], generator, intensity=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = net(x.unsqueeze(0))
            loss = refine_loss(logit.float(), y.unsqueeze(0).unsqueeze(0))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        scheduler.step()
        history.append(running / len(xs))
        if snapshot is not None and (epoch + 1) % every == 0:
            snapshot(epoch + 1)
    return history


@torch.no_grad()
def predict(net, x: torch.Tensor) -> torch.Tensor:
    net.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.sigmoid(net(x.unsqueeze(0)).float())[0, 0]


def choose(dice: np.ndarray, epochs: list[int]) -> dict:
    """dice: (epochs, patients, thresholds) -> E*, threshold (max mean Dice; fewer epochs, then ~0.5 on ties)."""
    mean = dice.mean(axis=1)
    best = mean.max()
    ties = np.argwhere(mean >= best - 1e-12)
    ties = sorted(ties.tolist(), key=lambda et: (epochs[et[0]], abs(GRID[et[1]] - 0.5)))
    e, t = ties[0]
    return {"epochs": int(epochs[e]), "scar": float(GRID[t]), "inner_dice_all": float(mean[e, t]),
            "inner_dice_all_epoch0_best": float(mean[0].max()),
            "curve_best_over_thresholds": {int(epochs[i]): round(float(mean[i].max()), 4) for i in range(len(epochs))}}


def command_select(args) -> None:
    _, _, device = v1.setup(args.device)
    stop = v1.Stop()
    epochs = list(range(0, MAX_EPOCHS + 1, EVERY))
    for fold in [int(f) for f in args.folds.split(",")]:
        fold_dir = RUN / f"fold_{fold}"
        if (fold_dir / "selection.json").exists():
            continue
        fold_dir.mkdir(parents=True, exist_ok=True)
        items = torch.load(v1.OUT / "maps" / f"fold_{fold}.pt", weights_only=False)
        assert len(items) == 84
        t0 = time.perf_counter()
        for j in range(4):
            part_file = fold_dir / f"inner_{j}.npz"
            if part_file.exists():
                continue
            train_items = [it for it in items if it["inner"] != j]
            held = [it for it in items if it["inner"] == j]
            xs = [prob_input(it["x"].to(device).float()) for it in train_items]
            ys = [it["y"].to(device) for it in train_items]
            probe = list(range(0, len(xs), max(1, len(xs) // 12)))[:12]     # training-fit monitor
            torch.manual_seed(4000 + 10 * fold + j)
            net = network(device)
            held_dice, train_dice = [], []

            def snapshot(epoch, net=net, held=held, xs=xs, ys=ys, probe=probe):
                held_dice.append(np.stack([patient_dice_grid(predict(net, prob_input(it["x"].to(device).float())),
                                                             it["y"].to(device)) for it in held]))
                train_dice.append(float(np.mean([patient_dice_grid(predict(net, xs[i]), ys[i])[18] for i in probe])))
            history = train(net, xs, ys, MAX_EPOCHS, 4000 + 10 * fold + j, snapshot)
            np.savez(part_file, dice=np.stack(held_dice), train_dice=np.array(train_dice),
                     history=np.array(history), case_ids=np.array([it["case_id"] for it in held]))
            print(f"[fold {fold} inner {j}] {time.perf_counter() - t0:.0f} s; held Dice@0.5 by epoch "
                  f"{[round(float(d[:, 18].mean()), 3) for d in held_dice[::4]]}; train {np.round(train_dice[::4], 3).tolist()}",
                  flush=True)
            if stop.requested():
                print("stopped; resume with the same command")
                return
        parts = [np.load(fold_dir / f"inner_{j}.npz") for j in range(4)]
        dice = np.concatenate([p["dice"] for p in parts], axis=1)            # (epochs, 84, thresholds)
        selection = choose(dice, epochs)
        selection["train_dice_at_0.5_by_epoch"] = {int(e): round(float(np.mean([p["train_dice"][i] for p in parts])), 4)
                                                   for i, e in enumerate(epochs)}
        selection["inner_dice_at_0.5_by_epoch"] = {int(e): round(float(dice[i, :, 18].mean()), 4)
                                                   for i, e in enumerate(epochs)}
        selection["gate_3d_helps_inside_fold"] = selection["epochs"] > 0
        atomic_write_json(selection, fold_dir / "selection.json")
        print(json.dumps({k: v for k, v in selection.items()}, indent=1), flush=True)


def command_final(args) -> None:
    _, _, device = v1.setup(args.device)
    for fold in range(5):
        selection = json.loads((RUN / f"fold_{fold}" / "selection.json").read_text(encoding="utf-8"))
        if selection["epochs"] == 0:
            continue
        items = torch.load(v1.OUT / "maps" / f"fold_{fold}.pt", weights_only=False)
        xs = [prob_input(it["x"].to(device).float()) for it in items]
        ys = [it["y"].to(device) for it in items]
        for r in (0, 1, 2):
            path = RUN / f"fold_{fold}" / f"r{r}" / "refine3d.pt"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(5000 + 10 * fold + r)
            net = network(device)
            t0 = time.perf_counter()
            history = train(net, xs, ys, selection["epochs"], 5000 + 10 * fold + r)
            torch.save(net.state_dict(), path)
            atomic_write_json({"epochs": selection["epochs"], "history_last": history[-3:],
                               "seconds": time.perf_counter() - t0}, path.parent / "training.json")
            print(f"[fold {fold} r{r}] {selection['epochs']} epochs on 84, {time.perf_counter() - t0:.0f} s", flush=True)


def command_evaluate(args) -> None:
    config, geometry, device = v1.setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    sources = ["cv_nocmr_s2026"] if args.variant == "A" else [f"cv_nocmr_s{s}" for s in v1.SEEDS]
    for r in (0, 1, 2):
        out = RUN / f"eval_{args.variant}" / f"r{r}"
        if (out / "patients_oof.csv").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        patients, components = [], []
        for fold in range(5):
            selection = json.loads((RUN / f"fold_{fold}" / "selection.json").read_text(encoding="utf-8"))
            members = [load_cascade(v1.V4 / s / f"fold_{fold}" / "models", config, device) for s in sources]
            myo_t = float(np.mean([json.loads((v1.V4 / s / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))["myo"]
                                   for s in sources]))
            net = None
            if selection["epochs"] > 0:
                net = network(device)
                net.load_state_dict(torch.load(RUN / f"fold_{fold}" / f"r{r}" / "refine3d.pt", map_location="cpu",
                                               weights_only=True))
                net.eval()
            thr = {"myo": myo_t, "scar": selection["scar"]}
            crop = detector(fold, config, device)

            @torch.no_grad()
            def predictor(image, spacing, centre, members=members, net=net):
                window, x = v1.cascade_maps(image, spacing, members, centre, geometry)
                prob = (predict(net, prob_input(x)) if net is not None else x[2]).unsqueeze(0)   # (1, S, H, W)
                shape = tuple(image.shape[-2:])
                as_slices = lambda t: t.permute(1, 0, 2, 3)                                      # noqa: E731
                return VolumePrediction(restore_physical(as_slices(x[1:2]), window, shape)[:, 0],
                                        restore_physical(as_slices(prob), window, shape)[:, 0],
                                        restore_physical(as_slices(x[3:4]), window, shape)[:, 0])
            split = json.loads((v1.V4 / sources[0] / f"fold_{fold}" / "split.json").read_text("utf-8"))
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
        pd.DataFrame(patients).to_csv(out / "patients_oof.csv", index=False)
        pd.DataFrame(components).to_csv(out / "components_oof.csv", index=False)
        print(f"eval {args.variant} r{r} done", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("select", "final", "evaluate"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--variant", default="A", choices=("A", "B"))
    args = parser.parse_args()
    {"select": command_select, "final": command_final, "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
