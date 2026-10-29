"""Stage 5b (PLAN.md): DARTS search of the ScarSegNet backbone, one search per CV fold and seed.

Pre-registration: JOURNAL.md, "этап 5b — DARTS; ПРЕДРЕГИСТРАЦИЯ".

The search sees only the fold's training patients (EMIDEC + MyoPS, the v1 split): they are halved
(stratified by dataset and scar) into a weight set and an architecture set.  First-order DARTS:
after a warm-up of weights only, every step updates the weights on a weight-set batch (with the
standard augmentation) and the architecture on an architecture-set batch.  The loss is ScarSegNet's
``fibroseg_energy``; MyoSegNet (the myocardium channel) is the fold's network of ``cv_nocmr_s<seed>``;
the coupling is the stage-5a decision.  Output: ``<out>/fold_k/s<seed>/genotype.json`` + log.

Interruptible: Ctrl+C or ``<out>/STOP``; the state is saved every epoch and the same command resumes.

    python -I scripts/v4_darts.py search --folds 0,1,2,3,4 --seeds 2026,2027,2028
    python -I scripts/v4_darts.py stability
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.augment import AugmentConfig, augment_batch  # noqa: E402
from cardiomri_gpu.checkpoint import StopController, atomic_write_json  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.darts import OPS, build_scar, derive  # noqa: E402
from cardiomri_gpu.datasets import (build_physical_cache, class_weights_from,  # noqa: E402
                                    manifest_records, set_pad_mode)
from cardiomri_gpu.determinism import RunContext  # noqa: E402
from cardiomri_gpu.engine import Trainer  # noqa: E402
from cardiomri_gpu.losses import fibroseg_energy  # noqa: E402
from cardiomri_gpu.models import MyoSegNet  # noqa: E402
from v4_cv import CENTRE_RULE, MANIFEST, split_for  # noqa: E402

POOL = ("EMIDEC", "MyoPS")
OUT = ROOT / "outputs/v4/darts"
EPOCHS, WARMUP, BATCH = 60, 15, 16
LR_W, WD_W = 1e-3, 1e-4
LR_A, WD_A, BETAS_A = 1e-3, 1e-3, (0.5, 0.999)   # ~800 arch steps in total -> 1e-3 (pre-registered)


def coupling_decision() -> str:
    path = ROOT / "outputs/v4/coupling_decision.json"
    return json.loads(path.read_text(encoding="utf-8"))["coupling"] if path.exists() else "standard"


def halves(records, seed: int, fold: int):
    rng = random.Random(seed * 100 + fold + 11)
    out = ([], [])
    for key in sorted({(r.dataset, bool(r.is_pathological)) for r in records}):
        group = sorted((r for r in records if (r.dataset, bool(r.is_pathological)) == key),
                       key=lambda r: r.case_id)
        rng.shuffle(group)
        for i, r in enumerate(group):
            out[i % 2].append(r)
    return out


def scar_input(cache, myo, config, context, override=None):
    trainer = Trainer({"myo": myo}, config, context, None)
    return trainer.scar_inputs(cache, override=override)


def search(fold: int, seed: int, args, config, context, stop) -> None:
    out = OUT / f"fold_{fold}" / f"s{seed}"
    if (out / "genotype.json").exists():
        print(f"fold {fold} seed {seed}: done, skipped", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    device = context.device
    records = manifest_records(MANIFEST, roles=("cv",), datasets=POOL)
    index = {r.case_id: r for r in records}
    split = split_for(fold, records, 2026, POOL)
    train = [index[c] for c in split["train"]]
    w_records, a_records = halves(train, seed, fold)
    geometry = dict(roi_extent_mm=140.0, roi_size=config.data.roi_size, full_extent_mm=360.0,
                    full_size=config.data.full_size,
                    percentile=(config.data.percentile_low, config.data.percentile_high))
    caches = [build_physical_cache(r, device, geometry["roi_extent_mm"], geometry["roi_size"],
                                   geometry["full_extent_mm"], geometry["full_size"],
                                   geometry["percentile"], with_full_frame=False,
                                   centre_rule=CENTRE_RULE) for r in (w_records, a_records)]
    myo = MyoSegNet(tuple(config.model.channels), config.model.cbam_reduction)
    myo.load_state_dict(torch.load(ROOT / f"outputs/v4/cv_nocmr_s{seed}/fold_{fold}/models/myo.pt",
                                   map_location="cpu", weights_only=True))
    myo.to(device).eval()
    overrides = (None, None)
    if args.coupling == "crossfit":
        from v4_cv import crossfit_myo
        full = build_physical_cache(train, device, geometry["roi_extent_mm"], geometry["roi_size"],
                                    geometry["full_extent_mm"], geometry["full_size"],
                                    geometry["percentile"], with_full_frame=False,
                                    centre_rule=CENTRE_RULE)
        prob = crossfit_myo(train, full, config, context, geometry, args, fold, out, stop, None,
                            split_seed=2026)
        per_case = {cid: prob[full.case_index == i] for i, cid in enumerate(full.case_ids)}
        overrides = tuple(torch.cat([per_case[c] for c in cache.case_ids]) for cache in caches)
        del full
    with torch.no_grad():
        inputs = [scar_input(c, myo, config, context, o) for c, o in zip(caches, overrides)]
    targets = [c.target for c in caches]
    weights = class_weights_from(caches[0], config.model.num_classes).to(device)
    fibro = tuple(config.loss.fibroseg_weights)

    torch.manual_seed(seed * 1000 + fold)
    net = build_scar(config, search=True).to(device)
    w_params, a_params = net.net.weight_parameters(), net.net.arch_parameters()
    # the PDE layer's parameters are network weights too
    w_params += [p for n, p in net.named_parameters() if not n.startswith("net.")]
    opt_w = torch.optim.AdamW(w_params, lr=LR_W, weight_decay=WD_W)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, EPOCHS)
    opt_a = torch.optim.Adam(a_params, lr=LR_A, betas=BETAS_A, weight_decay=WD_A)
    gen = torch.Generator().manual_seed(seed * 7 + fold)
    aug_gen = torch.Generator().manual_seed(seed * 13 + fold)
    noise_gen = torch.Generator(device=device).manual_seed(seed * 17 + fold)
    start, log = 0, []
    state_path = out / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        net.load_state_dict(state["net"])
        opt_w.load_state_dict(state["opt_w"])
        opt_a.load_state_dict(state["opt_a"])
        sched.load_state_dict(state["sched"])
        gen.set_state(state["gen"])
        aug_gen.set_state(state["aug_gen"])
        noise_gen.set_state(state["noise_gen"].to(noise_gen.get_state().device)
                            if hasattr(state["noise_gen"], "to") else state["noise_gen"])
        start, log = state["epoch"], state["log"]
        print(f"fold {fold} seed {seed}: resumed at epoch {start}", flush=True)
    augment = AugmentConfig()

    def loss_of(x, y):
        with context.autocast():
            output = net(x)
        return fibroseg_energy(output, y, (1.0, 1.0), weights, fibro)[0]

    t0 = time.perf_counter()
    for epoch in range(start, EPOCHS):
        net.train()
        n_w = inputs[0].shape[0]
        order = torch.randperm(n_w, generator=gen)
        a_order = torch.randperm(inputs[1].shape[0], generator=gen)
        sums = {"w": 0.0, "a": 0.0}
        steps = 0
        for b in range(0, n_w, BATCH):
            idx = order[b:b + BATCH].to(device)
            x, y = augment_batch(inputs[0][idx], targets[0][idx], augment, aug_gen, 1, noise_gen)
            opt_w.zero_grad(set_to_none=True)
            loss = loss_of(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(w_params, config.train.grad_clip)
            opt_w.step()
            sums["w"] += float(loss.detach())
            if epoch >= WARMUP:
                j = a_order[(steps * BATCH) % len(a_order):][:BATCH].to(device)
                if len(j) < 2:
                    j = a_order[:BATCH].to(device)
                opt_a.zero_grad(set_to_none=True)
                a_loss = loss_of(inputs[1][j], targets[1][j])
                a_loss.backward()
                opt_a.step()
                sums["a"] += float(a_loss.detach())
            steps += 1
        sched.step()
        probs = torch.softmax(net.net.alpha_ops.detach().float(), -1)
        entropy = float(-(probs * probs.clamp_min(1e-9).log()).sum(-1).mean())
        skip_share = float(probs[:, OPS.index("skip")].mean())
        log.append({"epoch": epoch + 1, "loss_w": sums["w"] / steps, "loss_a": sums["a"] / steps,
                    "alpha_entropy": entropy, "skip_weight_mean": skip_share,
                    "seconds": time.perf_counter() - t0})
        torch.save({"net": net.state_dict(), "opt_w": opt_w.state_dict(), "opt_a": opt_a.state_dict(),
                    "sched": sched.state_dict(), "gen": gen.get_state(), "aug_gen": aug_gen.get_state(),
                    "noise_gen": noise_gen.get_state(), "epoch": epoch + 1, "log": log},
                   str(state_path) + ".tmp")
        Path(str(state_path) + ".tmp").replace(state_path)
        if (epoch + 1) % 10 == 0:
            print(f"fold {fold} seed {seed} epoch {epoch + 1}: w {log[-1]['loss_w']:.4f} "
                  f"a {log[-1]['loss_a']:.4f} H(alpha) {entropy:.3f} skip {skip_share:.3f} "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
        if stop.requested():
            print("stop requested; resume with the same command", flush=True)
            raise SystemExit(0)
    genotype = derive(net.net)
    genotype.update({"fold": fold, "seed": seed, "coupling": args.coupling,
                     "w_patients": len(w_records), "a_patients": len(a_records),
                     "epochs": EPOCHS, "warmup": WARMUP})
    atomic_write_json(genotype, out / "genotype.json")
    atomic_write_json(log, out / "search_log.json")
    state_path.unlink(missing_ok=True)
    print(f"fold {fold} seed {seed}: genotype {genotype['ops']} att {genotype['attention']}", flush=True)


def command_search(args) -> None:
    global OUT, EPOCHS, WARMUP
    if args.smoke:                       # pipeline check only: 2 epochs, separate directory
        OUT, EPOCHS, WARMUP = ROOT / "outputs/v4/darts_smoke", 2, 1
    set_pad_mode("masked")
    args.coupling = coupling_decision()
    set_coupling("standard" if args.coupling == "crossfit" else args.coupling)
    config = load_config(ROOT / "configs/joint_physical.yaml")
    context = RunContext.create(args.device, config.seed, config.precision, config.strict_determinism)
    args.checkpoint_every = 120.0
    OUT.mkdir(parents=True, exist_ok=True)
    stop = StopController(OUT / "STOP").install()
    for seed in [int(s) for s in args.seeds.split(",")]:
        for fold in [int(f) for f in args.folds.split(",")]:
            search(fold, seed, args, config, context, stop)
            torch.cuda.empty_cache()
    stop.uninstall()


def command_stability(args) -> None:
    genotypes = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("fold_*/s*/genotype.json"))]
    ops = np.array([g["ops"] for g in genotypes])
    rows = []
    for k in range(ops.shape[1]):
        values, counts = np.unique(ops[:, k], return_counts=True)
        rows.append({"position": k, "modal_op": values[counts.argmax()],
                     "modal_share": round(float(counts.max()) / len(ops), 3),
                     "distinct": int(len(values))})
    att = [g["attention"] for g in genotypes]
    summary = {"n_genotypes": len(genotypes), "positions": rows,
               "mean_modal_share": round(float(np.mean([r["modal_share"] for r in rows])), 3),
               "chance_modal_share_reference": round(1.0 / len(OPS), 3),
               "attention": {a: att.count(a) for a in set(att)},
               "op_frequency": {o: int((ops == o).sum()) for o in OPS},
               "skip_replaced_total": int(sum(len(g.get("skip_replaced", [])) for g in genotypes))}
    atomic_write_json(summary, OUT / "stability.json")
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("search", "stability"))
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    {"search": command_search, "stability": command_stability}[args.command](args)


if __name__ == "__main__":
    main()
