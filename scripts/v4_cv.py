"""Stage 3 (PLAN.md): v4_base -- the v1 cascade recipe cross-validated on the v0.4 LGE pool.

Pre-registration: JOURNAL.md, "2026-10-16 (этап 3 — v4_base; ПРЕДРЕГИСТРАЦИЯ до обучения)".

* pool: manifest role ``cv`` (EMIDEC 80 + MyoPS 25 + CMR-MULTI 35), folds from the manifest;
* inner validation: EMIDEC/MyoPS exactly as v1 (``cv_joint.fold_split`` on the v0.3.2 folds), plus
  4 CMR-MULTI patients (3 with scar + 1 without) of the remaining folds;
* MyoSegNet + ScarSegNet trained per fold (v1 hyper-parameters); the ROI at validation / out-of-fold
  time comes from detector v2 of the same fold (rule ``freq``); no CropNet is trained here;
* preprocessing v0.4: pad mode ``masked``, training ROI centre ``component``;
* thresholds tuned on the inner validation; out-of-fold scoring without post-processing.
  Test sets are NOT scored here (opened once after stage 4).

Interruptible: Ctrl+C or ``<out>/STOP``; the same command resumes (finished phases are skipped, a
training stage continues from its last snapshot).

    python -I scripts/v4_cv.py --train-seed 2026 --out outputs/v4/cv_base_s2026
    python -I scripts/v4_cv.py --out outputs/v4/cv_base_s2026 --status
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import (AsyncWriter, StageCheckpointer, StopController,  # noqa: E402
                                      StopRequested, atomic_write_json)
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.aux_contrast import DROPOUT as AUX_DROPOUT, SERIES as AUX_SERIES, set_aux_contrast  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.label_noise import set_label_grey, set_label_shift  # noqa: E402
from cardiomri_gpu.darts import build_scar, random_genotype  # noqa: E402
from cardiomri_gpu.datasets import (build_physical_cache, class_weights_from,  # noqa: E402
                                    manifest_records, set_pad_mode)
from cardiomri_gpu.determinism import RunContext, seed_everything  # noqa: E402
from cardiomri_gpu.engine import Trainer  # noqa: E402
from cardiomri_gpu.inference import tune_thresholds, validation_probabilities_physical  # noqa: E402
from cardiomri_gpu.models import CropNet, MyoSegNet, build_models  # noqa: E402
from cardiomri_gpu.postprocess import predict_and_describe, score  # noqa: E402
from cardiomri_gpu.resources import peak_rss_mb  # noqa: E402
from cardiomri_gpu.runlog import RunLogger  # noqa: E402
from cv_joint import fold_split  # noqa: E402  (v1 inner-validation algorithm)

MANIFEST = ROOT / "data/v4_manifest.csv"
REFERENCE_FOLDS = ROOT / "outputs/reference_v032/cv_folds.json"
DETECTOR = ROOT / "outputs/v4/detector"
LGE = ("EMIDEC", "MyoPS", "CMR-MULTI-LGE")
PHASES = ("train", "thresholds", "evaluate")
CMR_INNER = {"scar": 3, "no_scar": 1}
PAD_MODE = "masked"
CENTRE_RULE = "component"
ROI_RULE = "freq"


def split_for(fold: int, records, split_seed: int, train_pool=LGE) -> dict:
    reference = json.loads(REFERENCE_FOLDS.read_text(encoding="utf-8"))
    v1 = fold_split(reference, fold, split_seed)                # EMIDEC/MyoPS: as in v1
    cmr = [r for r in records if r.dataset == "CMR-MULTI-LGE"]
    rest = [r for r in cmr if r.fold != fold]
    rng = random.Random(split_seed * 100 + fold)
    inner = []
    for has_scar, key in ((True, "scar"), (False, "no_scar")):
        group = sorted(r.case_id for r in rest if bool(r.has_scar) == has_scar)
        rng.shuffle(group)
        inner += group[:CMR_INNER[key]]
    use_cmr = "CMR-MULTI-LGE" in train_pool
    return {
        # held-out CMR-MULTI cases are scored even when CMR-MULTI is not trained on (then: unseen set)
        "heldout": v1["heldout_emidec"] + v1["heldout_myops"]
                   + sorted(r.case_id for r in cmr if r.fold == fold),
        "val": v1["val_emidec"] + v1["val_myops"] + (sorted(inner) if use_cmr else []),
        "train": v1["train_emidec"] + v1["train_myops"]
                 + (sorted(r.case_id for r in rest if r.case_id not in inner) if use_cmr else []),
    }


def detector(fold: int, config, device) -> list[CropNet]:
    net = CropNet(tuple(config.model.crop_channels))
    net.load_state_dict(torch.load(DETECTOR / f"fold_{fold}" / "crop.pt", map_location="cpu",
                                   weights_only=True))
    return [net.to(device).eval()]


def crossfit_myo(train_records, cache, config, context, geometry, args, fold, fold_dir, stop, logger,
                 split_seed: int) -> torch.Tensor:
    """Myocardium probability of every training slice from a MyoSegNet that did not see its patient.

    The training patients are split in two halves (stratified by dataset and scar, seed
    split_seed*100 + fold + 7); a MyoSegNet trained on one half predicts the other.  The global RNG
    state is saved and restored, so the per-fold initial weights of the rest of the run are unchanged.
    """
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    rng = random.Random(split_seed * 100 + fold + 7)
    halves: list[list] = [[], []]
    for key in sorted({(r.dataset, bool(r.is_pathological)) for r in train_records}):
        group = sorted((r for r in train_records if (r.dataset, bool(r.is_pathological)) == key),
                       key=lambda r: r.case_id)
        rng.shuffle(group)
        for i, r in enumerate(group):
            halves[i % 2].append(r)
    probability = {}
    for h in (0, 1):
        sub = build_physical_cache(halves[h], context.device, geometry["roi_extent_mm"],
                                   geometry["roi_size"], geometry["full_extent_mm"],
                                   geometry["full_size"], geometry["percentile"],
                                   with_full_frame=False, centre_rule=CENTRE_RULE)
        torch.manual_seed(config.seed * 10 + h)
        net = MyoSegNet(tuple(config.model.channels), config.model.cbam_reduction)
        writer = AsyncWriter()
        factory = lambda stage, d=fold_dir / "checkpoints" / f"half{h}": StageCheckpointer(  # noqa: E731
            d, stage, stop, writer, args.checkpoint_every)
        trainer = Trainer({"myo": net}, config, context, None, checkpoints=factory, logger=logger,
                          log_prefix=f"[fold {fold} half {h}] ")
        trainer.train_myocardium(sub)
        writer.flush()
        net.eval()
        other = halves[1 - h]
        for record in other:
            probability[record.case_id] = None
        target = cache
        with torch.no_grad():
            for index, case_id in enumerate(target.case_ids):
                if case_id in probability and probability[case_id] is None:
                    sel = target.case_index == index
                    with context.autocast():
                        prob = torch.softmax(net(target.roi_image[sel]).float(), dim=1)[:, 1:2]
                    probability[case_id] = prob.float()
        del sub, net
        torch.cuda.empty_cache()
    out = torch.empty(cache.roi_image.shape[0], 1, *cache.roi_image.shape[-2:], device=context.device)
    for index, case_id in enumerate(cache.case_ids):
        out[cache.case_index == index] = probability[case_id]
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return out


def append_pseudo(cache, path: Path, target_key: str):
    """Stage 5d: the teacher-labelled slices of the unlabelled pool (``scripts/v4_pseudo.py``) appended
    to the training cache of ScarSegNet; ``target_key`` is ``target_u`` (u-selected, IGNORE elsewhere)
    or ``target_all``.  Class weights are computed before, on the labelled slices only."""
    pseudo = torch.load(path, map_location="cpu", weights_only=False)
    device = cache.roi_image.device
    roi = pseudo["roi_image"].float().to(device)
    offset = len(cache.case_ids)
    case_index = pseudo["case_index"].to(device)
    contexts = []
    for i in range(len(pseudo["case_ids"])):
        part = roi[case_index == i, 0]
        index = torch.arange(part.shape[0], device=device)
        neighbours = torch.stack([index.sub(1).clamp_min(0), index,
                                  index.add(1).clamp_max(part.shape[0] - 1)], dim=1)
        contexts.append(part[neighbours])
    cache.roi_image = torch.cat([cache.roi_image, roi])
    cache.context = torch.cat([cache.context, torch.cat(contexts)])
    cache.target = torch.cat([cache.target, pseudo[target_key].long().to(device)])
    cache.roi_spacing = torch.cat([cache.roi_spacing, pseudo["roi_spacing"].to(device)])
    cache.case_index = torch.cat([cache.case_index, case_index + offset])
    cache.case_ids = list(cache.case_ids) + list(pseudo["case_ids"])
    cache.dataset_index = torch.cat([cache.dataset_index,
                                     torch.ones(roi.shape[0], dtype=torch.long, device=device)])
    return cache, int(roi.shape[0])


def load_state(path: Path, n_folds: int) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"folds": {str(k): {p: False for p in PHASES} for k in range(n_folds)},
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


def run_fold(fold, split, index, config, context, geometry, args, state, out, stop, logger):
    fold_dir = out / f"fold_{fold}"
    phases = state["folds"][str(fold)]
    prefix = f"[fold {fold}] "
    pick = lambda ids: [index[c] for c in ids]  # noqa: E731
    models = build_models(config.model.channels, config.model.cbam_reduction,
                          config.model.num_classes, config.model.pde_steps,
                          config.model.crop_channels, learn_pde=not args.pde_fixed)
    cascade = {"myo": models["myo"], "scar": models["scar"]}
    genotype = None
    if args.scar_genotype == "darts":
        genotype = json.loads((ROOT / "outputs/v4/darts" / f"fold_{fold}" / f"s{config.seed}"
                               / "genotype.json").read_text(encoding="utf-8"))
    elif args.scar_genotype == "random":
        genotype = random_genotype(config.seed * 10 + fold)
    if genotype is not None:
        cascade["scar"] = build_scar(config, genotype)

    if not phases["train"]:
        train_records = pick(split["train"])
        counts = pd.Series([r.dataset for r in train_records]).value_counts().to_dict()
        logger.event(f"{prefix}training on {len(train_records)} patients {counts}", fold=fold,
                     kind="fold_start")
        cache = build_physical_cache(train_records, context.device, geometry["roi_extent_mm"],
                                     geometry["roi_size"], geometry["full_extent_mm"],
                                     geometry["full_size"], geometry["percentile"],
                                     with_full_frame=False, centre_rule=CENTRE_RULE)
        weights = class_weights_from(cache, config.model.num_classes)
        if args.pseudo:
            cache, added = append_pseudo(cache, Path(args.pseudo) / f"fold_{fold}" / "pseudo.pt",
                                         args.pseudo_target)
            logger.event(f"{prefix}pseudo-labelled slices appended: {added} ({args.pseudo_target})",
                         fold=fold, kind="pseudo")
        writer = AsyncWriter()
        factory = lambda stage: StageCheckpointer(fold_dir / "checkpoints", stage, stop,  # noqa: E731
                                                  writer, args.checkpoint_every)
        trainer = Trainer(cascade, config, context, weights, checkpoints=factory, logger=logger,
                          log_prefix=prefix)
        trainer.set_source_sampling(cache)
        if args.reuse_from:
            # stage-4 branch: MyoSegNet of an earlier run, only ScarSegNet trained again
            source = Path(args.reuse_from) / f"fold_{fold}" / "models" / "myo.pt"
            cascade["myo"].load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
            cascade["myo"].to(context.device)
            results = {"myo": {"reused_from": str(source)}}
        else:
            if args.init_myo:
                # stage 11b: MyoSegNet starts from the cine pre-training of this seed (ScarSegNet init unchanged)
                source = Path(args.init_myo) / "myo.pt"
                cascade["myo"].load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
                cascade["myo"].to(context.device)
            results = {"myo": trainer.train_myocardium(cache).to_dict()}
            if args.init_myo:
                results["myo"]["init_from"] = str(source)
        override = None
        if args.coupling == "crossfit":
            override = crossfit_myo(train_records, cache, config, context, geometry, args, fold,
                                    fold_dir, stop, logger, split_seed=args.split_seed)
            results["crossfit"] = "myocardium channel from two half-MyoSegNets (2-fold cross-fitting)"
        scar_input = trainer.scar_inputs(cache, override=override)
        results["scar"] = trainer.train_scar(cache, scar_input).to_dict()
        writer.flush()
        (fold_dir / "models").mkdir(parents=True, exist_ok=True)
        for key, module in cascade.items():
            torch.save(module.state_dict(), fold_dir / "models" / f"{key}.pt")
        if genotype is not None:
            atomic_write_json(genotype, fold_dir / "models" / "scar_genotype.json")
        if args.pde_steps is not None or args.pde_fixed:      # stage 7b: PDE ablation
            atomic_write_json({"pde_steps": int(config.model.pde_steps), "learn_pde": not args.pde_fixed},
                              fold_dir / "models" / "scar_arch.json")
        atomic_write_json({**results, "patients": counts, "pad_mode": PAD_MODE,
                           "centre_rule": CENTRE_RULE}, fold_dir / "training.json")
        del cache, scar_input
        torch.cuda.empty_cache()
        phases["train"] = True
        atomic_write_json(state, out / "state.json")
    else:
        for key, module in cascade.items():
            module.load_state_dict(torch.load(fold_dir / "models" / f"{key}.pt",
                                              map_location="cpu", weights_only=True))
    for module in cascade.values():
        module.to(context.device).eval()
    if stop.requested():
        raise StopRequested("stop requested between phases")
    models_eval = {**cascade, "crop": detector(fold, config, context.device)}

    thresholds_path = fold_dir / "thresholds.json"
    if not phases["thresholds"]:
        with torch.no_grad():
            probabilities, target, case_index, case_ids = validation_probabilities_physical(
                pick(split["val"]), models_eval, {"FibroSegNet": "fib"}, context.device,
                geometry["roi_extent_mm"], geometry["roi_size"], geometry["full_extent_mm"],
                geometry["full_size"], geometry["percentile"], roi_rule=ROI_RULE)
        tuned = tune_thresholds(probabilities, target, case_index, case_ids,
                                config.eval.threshold_grid_start, config.eval.threshold_grid_stop,
                                config.eval.threshold_grid_step)["FibroSegNet"]
        atomic_write_json(tuned, thresholds_path)
        phases["thresholds"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"{prefix}thresholds myo={tuned['myo']:.3f} scar={tuned['scar']:.3f}",
                     fold=fold, kind="thresholds")
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))

    if not phases["evaluate"]:
        with torch.no_grad():
            cases = [predict_and_describe(r, models_eval, thresholds, geometry, context.device)
                     for r in pick(split["heldout"])]
        frame = score(cases, None)
        frame["fold"], frame["cohort"], frame["variant"] = fold, "oof", "raw"
        frame.to_csv(fold_dir / "scores.csv", index=False)
        phases["evaluate"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"{prefix}OOF Dice myo {frame.dice_myo.mean():.4f}, scar "
                     f"{frame.dice_scar.mean():.4f}", fold=fold, kind="evaluated")


def print_status(out: Path) -> None:
    path = out / "state.json"
    if not path.exists():
        print(f"no run at {out}")
        return
    state = json.loads(path.read_text(encoding="utf-8"))
    for fold, phases in state["folds"].items():
        print(f"fold {fold}: " + "  ".join(f"{p}:{'done' if v else '-'}" for p, v in phases.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--folds", default=None)
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    parser.add_argument("--hnm-gamma", type=float, default=0.0,
                        help="online hard negative mining weight for ScarSegNet (engine.py)")
    parser.add_argument("--reuse-from", default=None,
                        help="CV directory whose MyoSegNet is reused; only ScarSegNet is trained")
    parser.add_argument("--train-pool", default=",".join(LGE),
                        help="datasets the cascade is trained (and thresholded) on; scoring always "
                             "covers the held-out cases of all LGE sets")
    parser.add_argument("--coupling", default="standard",
                        choices=("standard", "none", "dilate", "crossfit"),
                        help="how ScarSegNet sees the myocardium (cardiomri_gpu/coupling.py)")
    parser.add_argument("--scar-genotype", default=None, choices=("darts", "random"),
                        help="ScarSegNet backbone from the stage-5b search of this fold and seed, or a "
                             "random genotype from the same space (control)")
    parser.add_argument("--pseudo", default=None,
                        help="stage 5d: folder of v4_pseudo.py (fold_k/pseudo.pt) appended to ScarSegNet "
                             "training (needs --reuse-from: MyoSegNet is the teacher's)")
    parser.add_argument("--pseudo-target", default="target_u", choices=("target_u", "target_all"))
    parser.add_argument("--pde-steps", type=int, default=None,
                        help="stage 7b: ScarSegNet PDE steps (0 = no PDE layer); default from the config")
    parser.add_argument("--pde-fixed", action="store_true",
                        help="stage 7b: PDE eta and time not learned (fixed at their initial values)")
    parser.add_argument("--edl", action="store_true",
                        help="stage 7c: KL on misleading evidence only (annealed over 10 epochs) + expected log loss 0.3")
    parser.add_argument("--myo-scar-weight", type=float, default=1.0,
                        help="stage 9a: CE weight of scar pixels in the MyoSegNet loss (1 = standard loss)")
    parser.add_argument("--scar-band-ignore", type=int, default=0,
                        help="stage 11c-B: ScarSegNet Dice / WCE / boundary ignore pixels within N px of the GT scar boundary")
    parser.add_argument("--transmural-weight", type=float, default=0.0,
                        help="stage 11c-T: weight of the ray transmurality loss added to the ScarSegNet loss")
    parser.add_argument("--init-myo", default=None,
                        help="stage 11b: folder with myo.pt (cine pre-training) that initialises MyoSegNet")
    parser.add_argument("--label-shift-sd", type=float, default=0.0,
                        help="stage 11h: per-patient scar-contour offset ~ N(0, sd^2) mm in training / validation labels "
                             "(OOF scoring keeps the clean labels); needs --reuse-from")
    parser.add_argument("--label-grey-sd", type=float, default=0.0,
                        help="stage 11h-2: re-label each patient's grey zone with inclusion share clip(r_e + N(0, sd^2)) in "
                             "training / validation labels; needs --reuse-from")
    parser.add_argument("--dsoft", action="store_true",
                        help="stage 11e: ScarSegNet with the 7c evidential objective on a soft scar-contour target "
                             "(sigma = 1 px); needs --reuse-from")
    parser.add_argument("--aux-contrast", action="store_true",
                        help="stage 11a: MyoPS C0 / T2 (+ flag) as extra input channels of MyoSegNet and ScarSegNet, "
                             "zeros for sets without them; modality dropout 0.5 in training")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if args.status:
        print_status(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    set_pad_mode(PAD_MODE)
    config = load_config(ROOT / args.config)
    split_seed = int(config.seed)
    if args.train_seed is not None:
        config.seed = int(args.train_seed)
    config.train.train_controls = False
    if args.pde_steps is not None:
        config.model.pde_steps = int(args.pde_steps)
    if args.edl:
        config.loss.dirichlet_kl, config.loss.kl_anneal_epochs, config.loss.expected_log_weight = "misleading", 10, 0.3
    config.train.hnm_gamma = args.hnm_gamma
    identity = {"config": args.config, "train_seed": config.seed, "split_seed": split_seed,
                "pad_mode": PAD_MODE, "centre_rule": CENTRE_RULE, "roi_rule": ROI_RULE,
                "detector": str(DETECTOR.relative_to(ROOT)), "pool": list(LGE), "cmr_inner": CMR_INNER,
                "epochs": [config.train.epochs_myo, config.train.epochs_scar]}
    if args.hnm_gamma:                    # only non-default options enter the identity, so the
        identity["hnm_gamma"] = args.hnm_gamma            # base runs keep theirs unchanged
    if args.reuse_from:
        identity["reuse_from"] = str(args.reuse_from)
    if args.coupling != "standard":
        identity["coupling"] = args.coupling
        if not args.reuse_from:
            raise SystemExit("--coupling needs --reuse-from (MyoSegNet is reused; only ScarSegNet changes)")
    if args.scar_genotype:
        identity["scar_genotype"] = args.scar_genotype
    if args.pde_steps is not None:
        identity["pde_steps"] = int(args.pde_steps)
    if args.pde_fixed:
        identity["pde_fixed"] = True
    if args.edl:
        identity["edl"] = {"dirichlet_kl": "misleading", "kl_anneal_epochs": 10, "expected_log_weight": 0.3}
    if args.myo_scar_weight != 1.0:
        if args.reuse_from:
            raise SystemExit("--myo-scar-weight retrains MyoSegNet; it cannot be combined with --reuse-from")
        config.train.myo_scar_weight = float(args.myo_scar_weight)
        identity["myo_scar_weight"] = float(args.myo_scar_weight)
    if args.scar_band_ignore:
        config.loss.scar_band_ignore = int(args.scar_band_ignore)
        identity["scar_band_ignore"] = int(args.scar_band_ignore)
    if args.transmural_weight:
        config.loss.transmural_weight = float(args.transmural_weight)
        identity["transmural_weight"] = float(args.transmural_weight)
    if (args.scar_band_ignore or args.transmural_weight) and (args.edl or args.pseudo):
        raise SystemExit("--scar-band-ignore / --transmural-weight are for the standard ScarSegNet loss only")
    if args.init_myo:
        if args.reuse_from:
            raise SystemExit("--init-myo trains MyoSegNet; it cannot be combined with --reuse-from")
        identity["init_myo"] = str(args.init_myo)
    if args.label_shift_sd:
        if not args.reuse_from:
            raise SystemExit("--label-shift-sd changes the scar labels only; MyoSegNet comes from --reuse-from")
        identity["label_shift_sd_mm"] = float(args.label_shift_sd)
    set_label_shift(float(args.label_shift_sd), int(config.seed))
    if args.label_grey_sd:
        if not args.reuse_from:
            raise SystemExit("--label-grey-sd changes the scar labels only; MyoSegNet comes from --reuse-from")
        identity["label_grey_sd"] = float(args.label_grey_sd)
    set_label_grey(float(args.label_grey_sd), int(config.seed))
    if args.dsoft:
        if not args.reuse_from or args.edl or args.pseudo or args.scar_band_ignore or args.transmural_weight:
            raise SystemExit("--dsoft needs --reuse-from and is not combined with --edl / --pseudo / 11c flags")
        config.loss.dirichlet_kl, config.loss.kl_anneal_epochs, config.loss.expected_log_weight = "misleading", 10, 0.3
        config.loss.scar_soft_sigma = 1.0
        identity["dsoft"] = {"scar_soft_sigma": 1.0, "dirichlet_kl": "misleading", "kl_anneal_epochs": 10,
                             "expected_log_weight": 0.3}
    if args.aux_contrast:
        if args.reuse_from or args.init_myo or args.pseudo or args.coupling != "standard" or args.scar_genotype:
            raise SystemExit("--aux-contrast trains both nets from scratch with the standard coupling; it cannot be "
                             "combined with --reuse-from / --init-myo / --pseudo / --coupling / --scar-genotype")
        identity["aux_contrast"] = {"series": list(AUX_SERIES), "dropout": AUX_DROPOUT}
    set_aux_contrast(bool(args.aux_contrast))
    if args.pseudo:
        if not args.reuse_from:
            raise SystemExit("--pseudo needs --reuse-from (MyoSegNet of the teacher run)")
        identity["pseudo"] = str(args.pseudo)
        identity["pseudo_target"] = args.pseudo_target
    set_coupling("standard" if args.coupling == "crossfit" else args.coupling)
    args.split_seed = split_seed
    train_pool = tuple(args.train_pool.split(","))
    if train_pool != LGE:
        identity["train_pool"] = list(train_pool)
    identity_path = out / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise SystemExit(f"{out} was created with different settings")
    else:
        atomic_write_json(identity, identity_path)

    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    context = RunContext.create(args.device, config.seed, config.precision,
                                config.strict_determinism)
    seed_everything(config.seed)          # initial weights of fold k = (k+1)-th build_models draw
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": ROI_RULE, "myo_mode": "myosegnet"}
    records = manifest_records(MANIFEST, roles=("cv",), datasets=LGE)
    index = {r.case_id: r for r in records}
    state = load_state(out / "state.json", 5)
    atomic_write_json(state, out / "state.json")
    selected = [int(f) for f in args.folds.split(",")] if args.folds else list(range(5))
    started = time.perf_counter()
    try:
        for fold in range(5):
            if fold not in selected or all(state["folds"][str(fold)].values()):
                build_models(config.model.channels, config.model.cbam_reduction,
                             config.model.num_classes, config.model.pde_steps,
                             config.model.crop_channels,
                             learn_pde=not args.pde_fixed)      # keep the per-fold draw order
                continue
            split = split_for(fold, records, split_seed, train_pool)
            (out / f"fold_{fold}").mkdir(parents=True, exist_ok=True)
            atomic_write_json(split, out / f"fold_{fold}" / "split.json")
            t0 = time.perf_counter()
            run_fold(fold, split, index, config, context, geometry, args, state, out, stop, logger)
            logger.event(f"[fold {fold}] done in {time.perf_counter() - t0:.0f} s", fold=fold,
                         kind="fold_done", peak_rss_mb=peak_rss_mb())
            if stop.requested():
                raise StopRequested("stop requested after fold")
    except StopRequested as reason:
        logger.event(f"stopped cleanly ({reason}); resume with the same command", kind="stopped")
        stop.uninstall()
        logger.close()
        return
    frames = [pd.read_csv(out / f"fold_{k}" / "scores.csv") for k in range(5)
              if (out / f"fold_{k}" / "scores.csv").exists()]
    if len(frames) == 5:
        pd.concat(frames, ignore_index=True).to_csv(out / "oof_scores.csv", index=False)
    logger.event(f"CV finished in {time.perf_counter() - started:.0f} s this session", kind="cv_done")
    stop.uninstall()
    logger.close()


if __name__ == "__main__":
    main()
