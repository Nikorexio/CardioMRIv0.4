"""Stage 11b: MyoSegNet pre-trained on cine myocardium (ACDC, Sunnybrook, CMR-MULTI CINE), no LGE.

Pre-registration: JOURNAL.md, "этап 11b — предобучение MyoSegNet на cine; ПРЕДРЕГИСТРАЦИЯ".

The LGE MyoSegNet recipe unchanged (``configs/joint_physical.yaml``: 120 epochs, AdamW, cosine, augmentation; ROI grid
140 mm / 192 px, pad ``masked``, centre ``component``), on the ``aux`` cine cases of the manifest (ACDC ``aux_test`` is
not used).  One pre-training per train seed; the weights initialise ``v4_cv.py --init-myo``.

Interruptible: Ctrl+C or ``<out>/STOP``; the same command resumes the stage checkpoint.

    python -I scripts/v4_pretrain_myo.py --seed 2026
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import AsyncWriter, StageCheckpointer, StopController, atomic_write_json  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import build_physical_cache, class_weights_from, manifest_records, set_pad_mode  # noqa: E402
from cardiomri_gpu.determinism import RunContext, seed_everything  # noqa: E402
from cardiomri_gpu.engine import Trainer  # noqa: E402
from cardiomri_gpu.models import build_models  # noqa: E402
from cardiomri_gpu.runlog import RunLogger  # noqa: E402
from v4_cv import CENTRE_RULE, MANIFEST, PAD_MODE  # noqa: E402

CINE = ("ACDC", "Sunnybrook", "CMR-MULTI-CINE")
OUT = ROOT / "outputs/v4/pretrain_myo"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    args = parser.parse_args()
    out = OUT / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "myo.pt").exists():
        print(f"{out / 'myo.pt'} exists")
        return
    set_pad_mode(PAD_MODE)
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    config.seed = int(args.seed)
    config.train.train_controls = False
    context = RunContext.create(args.device, config.seed, config.precision, config.strict_determinism)
    records = manifest_records(MANIFEST, roles=("aux",), datasets=CINE)
    counts = pd.Series([r.dataset for r in records]).value_counts().to_dict()
    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    logger.event(f"pre-training MyoSegNet on {len(records)} cine cases {counts}", kind="start")
    started = time.perf_counter()
    cache = build_physical_cache(records, context.device, 140.0, config.data.roi_size, 360.0, config.data.full_size,
                                 (config.data.percentile_low, config.data.percentile_high), with_full_frame=False,
                                 centre_rule=CENTRE_RULE)
    logger.event(f"cache: {len(cache)} slices, {time.perf_counter() - started:.0f} s", kind="cache")
    seed_everything(config.seed * 1000 + 11)
    models = build_models(config.model.channels, config.model.cbam_reduction, config.model.num_classes,
                          config.model.pde_steps, config.model.crop_channels)
    cascade = {"myo": models["myo"], "scar": models["scar"]}
    weights = class_weights_from(cache, config.model.num_classes)
    writer = AsyncWriter()
    factory = lambda stage: StageCheckpointer(out / "checkpoints", stage, stop, writer,  # noqa: E731
                                              args.checkpoint_every)
    trainer = Trainer(cascade, config, context, weights, checkpoints=factory, logger=logger, log_prefix="[pre] ")
    trainer.set_source_sampling(cache)
    result = trainer.train_myocardium(cache).to_dict()
    writer.flush()
    torch.save(cascade["myo"].state_dict(), out / "myo.pt")
    atomic_write_json({"myo": result, "cases": counts, "slices": int(len(cache)), "seed": config.seed,
                       "pad_mode": PAD_MODE, "centre_rule": CENTRE_RULE,
                       "seconds": round(time.perf_counter() - started, 1)}, out / "training.json")
    logger.event(f"done, {time.perf_counter() - started:.0f} s", kind="done")


if __name__ == "__main__":
    main()
