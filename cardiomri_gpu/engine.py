"""Training engine.

What makes this the GPU version rather than "the CPU loop with ``.cuda()``":

1. **No host in the loop.**  The whole split lives on the device
   (:class:`~cardiomri_gpu.datasets.SliceCache`); batches are gathered by an index
   tensor, so there is no ``DataLoader``, no pinned staging buffer and no
   per-batch H2D copy.
2. **No synchronisation points.**  The distance channel -- the one construct that
   forced the CPU pipeline through SciPy on every step -- is produced by the
   batched device EDT.  Losses are accumulated into a device tensor and read back
   once per epoch, not once per step.
3. **Mixed precision where it is safe.**  Convolutions run under autocast;
   ``digamma``/``lgamma`` and the energy reductions stay fp32 (see
   :mod:`cardiomri_gpu.losses`).
4. **Reproducible batch order across devices.**  The permutation is drawn from a
   CPU generator with a fixed seed and then moved to the device, so a CPU run and
   a GPU run see the same samples in the same order and the comparison isolates
   arithmetic, not sampling.

The objective, optimiser, learning rates, epoch counts and batch sizes default to
the archived CPU experiment, so a like-for-like comparison is the default and the
improved configuration is opt-in.
"""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch
from torch import nn

from .augment import AugmentConfig, augment_batch
from .aux_contrast import aux_enabled, modality_dropout
from .checkpoint import StageCheckpointer, generator_states, restore_generators
from .config import RunConfig
from .datasets import SliceCache
from .determinism import RunContext
from .coupling import myo_channels
from .edt import normalized_distance_channel  # noqa: F401
from .losses import (binary_segmentation_loss, dice_cross_entropy,
                     dice_cross_entropy_scar_weighted, false_scar_penalty, fibroseg_energy,
                     scar_boundary_ignore, transmural_ray_loss, fibroseg_energy_soft)


@dataclass
class StageResult:
    name: str
    history: list[float] = field(default_factory=list)
    seconds: float = 0.0
    samples: int = 0
    peak_memory_mb: float = 0.0
    peak_reserved_mb: float = 0.0

    @property
    def samples_per_second(self) -> float:
        return float(self.samples / self.seconds) if self.seconds > 0 else float("nan")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "history": self.history, "seconds": self.seconds,
                "samples": self.samples, "samples_per_second": self.samples_per_second,
                "peak_memory_mb": self.peak_memory_mb, "peak_reserved_mb": self.peak_reserved_mb}


def batch_indices(count: int, batch_size: int, shuffle: bool, generator: torch.Generator,
                  device: torch.device) -> list[torch.Tensor]:
    """Batch index tensors for one epoch.

    The permutation is drawn on the CPU generator and then moved, which keeps the
    sample order identical between a CPU run and a GPU run with the same seed.
    """
    order = (torch.randperm(count, generator=generator) if shuffle
             else torch.arange(count))
    order = order.to(device, non_blocking=True)
    return list(torch.split(order, batch_size))


def maybe_compile(module: nn.Module) -> nn.Module:
    """``torch.compile`` the module, or return it untouched with a warning.

    Inductor needs a working Triton backend, which is not present in every
    Windows install.  A pipeline that silently crashes when a speed switch is
    flipped is worse than one that says the switch did nothing, so the failure is
    reported and the eager module is kept.
    """
    try:
        return torch.compile(module)
    except Exception as error:  # pragma: no cover - depends on the local toolchain
        print(f"torch.compile unavailable, running eager: {error}", flush=True)
        return module


def build_optimizer(module: nn.Module, lr: float, weight_decay: float,
                    kind: str = "adamw", fused: bool = False,
                    device: torch.device | None = None) -> torch.optim.Optimizer:
    """AdamW by default; ``fused=True`` uses the single-kernel CUDA path."""
    use_fused = bool(fused) and device is not None and device.type == "cuda"
    if kind.lower() == "adamw":
        return torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay,
                                 fused=use_fused or None)
    if kind.lower() == "sgd":
        return torch.optim.SGD(module.parameters(), lr=lr, momentum=0.9,
                               weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"unknown optimizer: {kind}")


def build_scheduler(optimizer: torch.optim.Optimizer, kind: str, epochs: int,
                    warmup: int = 0):
    if kind == "none" or epochs <= 0:
        return None
    if kind == "cosine":
        if warmup > 0:
            warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1,
                                                     total_iters=warmup)
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                                T_max=max(1, epochs - warmup))
            return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], [warmup])
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    raise ValueError(f"unknown scheduler: {kind}")


class Trainer:
    """Stage-wise trainer for the cascade and the control baselines."""

    def __init__(self, models: dict[str, nn.Module], config: RunConfig, context: RunContext,
                 class_weights: torch.Tensor | None = None,
                 checkpoints: Callable[[str], StageCheckpointer | None] | None = None,
                 logger=None, log_prefix: str = "") -> None:
        """``checkpoints`` maps a stage name to its checkpointer (or ``None``);
        ``logger`` is a :class:`cardiomri_gpu.runlog.RunLogger`.  Both are
        optional: without them the trainer behaves exactly as before."""
        self.models = models
        self.checkpoints = checkpoints
        self.logger = logger
        self.log_prefix = log_prefix
        self.config = config
        self.context = context
        self.device = context.device
        self.class_weights = (class_weights.to(self.device) if class_weights is not None else None)
        # per-slice draw weights of the source-sampling rule; None = one permutation per epoch
        self.source_weights: torch.Tensor | None = None
        memory_format = (torch.channels_last if config.train.channels_last and
                         self.device.type == "cuda" else torch.contiguous_format)
        for model in models.values():
            model.to(self.device, memory_format=memory_format)
        self.memory_format = memory_format
        self.scaler = torch.amp.GradScaler(self.device.type,
                                           enabled=context.amp_dtype == torch.float16)
        self.augment = AugmentConfig() if config.train.augment else None
        if config.train.compile_model:
            self.models = {k: maybe_compile(m) for k, m in models.items()}

    # ------------------------------------------------------------------ #
    # generic stage loop
    # ------------------------------------------------------------------ #
    def _run_stage(self, name: str, module: nn.Module, inputs: torch.Tensor,
                   targets: torch.Tensor, loss_fn: Callable[..., torch.Tensor],
                   epochs: int, batch_size: int, lr: float,
                   extras: Sequence[torch.Tensor] = (), verbose: bool = True,
                   intensity_channels: int = 1,
                   sample_weights: Callable[[int], torch.Tensor | None] | None = None,
                   batch_transform: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
                   ) -> StageResult:
        result = StageResult(name)
        if epochs <= 0:
            return result
        checkpointer = self.checkpoints(name) if self.checkpoints is not None else None
        if checkpointer is not None:
            finished = checkpointer.completed()
            if finished is not None:
                module.load_state_dict(finished["model"])
                result.history = list(finished["history"])
                result.seconds = float(finished["seconds"])
                result.samples = int(finished["samples"])
                result.peak_memory_mb = float(finished.get("peak_memory_mb", 0.0))
                self._log(f"{name}: already complete ({len(result.history)} epochs), skipped",
                          stage=name, kind="skip")
                return result
        optimizer = build_optimizer(module, lr, self.config.train.weight_decay,
                                    self.config.train.optimizer,
                                    self.config.train.fused_optimizer, self.device)
        scheduler = build_scheduler(optimizer, self.config.train.scheduler, epochs,
                                    self.config.train.warmup_epochs)
        generator = torch.Generator()
        # zlib.crc32 instead of hash(): Python string hashing is randomised per
        # process, which would silently break run-to-run reproducibility.
        generator.manual_seed(self.config.seed + zlib.crc32(name.encode()) % 10_000)
        augment_generator = torch.Generator()
        augment_generator.manual_seed(self.config.seed + zlib.crc32(b"aug" + name.encode()) % 10_000)
        # The per-pixel noise field is drawn on the device: drawing it on the host
        # would copy a batch-sized tensor over PCIe every step (measured ~15x
        # slower per epoch than everything else combined).
        noise_generator = torch.Generator(device=self.device)
        noise_generator.manual_seed(self.config.seed + zlib.crc32(b"noise" + name.encode()) % 10_000)
        count = int(inputs.shape[0])
        start_epoch, previous_seconds = 0, 0.0
        if checkpointer is not None:
            state = checkpointer.load()
            if state is not None:
                module.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                if scheduler is not None and state.get("scheduler") is not None:
                    scheduler.load_state_dict(state["scheduler"])
                if self.scaler.is_enabled() and state.get("scaler") is not None:
                    self.scaler.load_state_dict(state["scaler"])
                restore_generators(state["generators"], generator, augment_generator,
                                   noise_generator)
                result.history = list(state["history"])
                result.samples = int(state["samples"])
                previous_seconds = float(state["seconds"])
                start_epoch = int(state["epoch"])
                self._log(f"{name}: resumed at epoch {start_epoch}/{epochs}",
                          stage=name, kind="resume", epoch=start_epoch)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.context.synchronize()
        start = time.perf_counter()

        def snapshot(done: int) -> dict:
            return {"epoch": done, "model": module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else None,
                    "generators": generator_states(generator, augment_generator,
                                                   noise_generator),
                    "history": list(result.history), "samples": result.samples,
                    "seconds": previous_seconds + (time.perf_counter() - start)}

        for epoch in range(start_epoch, int(epochs)):
            module.train()
            # Loss accumulation stays on the device; one read-back per epoch.
            running = torch.zeros((), device=self.device, dtype=torch.float64)
            weights = sample_weights(epoch) if sample_weights is not None else None
            if weights is None and self.source_weights is not None and \
                    len(self.source_weights) == count:
                weights = self.source_weights
            if weights is None:
                batches = batch_indices(count, batch_size, True, generator, self.device)
            else:
                # weighted sampling with replacement, drawn on the CPU generator
                order = torch.multinomial(weights.detach().double().cpu(), count,
                                          replacement=True, generator=generator)
                batches = list(torch.split(order.to(self.device, non_blocking=True),
                                           batch_size))
            module.train()
            for index in batches:
                x = inputs[index]
                if self.memory_format == torch.channels_last and x.ndim == 4:
                    x = x.contiguous(memory_format=torch.channels_last)
                y = targets[index]
                if batch_transform is not None:
                    # stage-specific transform before the generic augmentation (v0.4: the
                    # detector's pre-crop simulation); gets the global slice indices
                    x, y = batch_transform(x, y, index)
                if self.augment is not None:
                    x, y = augment_batch(x, y, self.augment, augment_generator,
                                         intensity_channels, noise_generator)
                extra = tuple(e[index] for e in extras)
                with self.context.autocast():
                    output = module(x)
                loss = loss_fn(output, y, *extra)
                optimizer.zero_grad(set_to_none=True)
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                    if self.config.train.grad_clip > 0:
                        self.scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(module.parameters(), self.config.train.grad_clip)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    if self.config.train.grad_clip > 0:
                        nn.utils.clip_grad_norm_(module.parameters(), self.config.train.grad_clip)
                    optimizer.step()
                running += loss.detach().double()
                result.samples += int(index.numel())
            if scheduler is not None:
                scheduler.step()
            epoch_loss = float(running / max(len(batches), 1))   # the one sync per epoch
            result.history.append(epoch_loss)
            if verbose:
                elapsed = time.perf_counter() - start
                per_epoch = elapsed / max(epoch + 1 - start_epoch, 1)
                self._log(f"{name}: epoch {epoch + 1}/{epochs}, loss={epoch_loss:.6f}",
                          stage=name, kind="epoch", epoch=epoch + 1, epochs=int(epochs),
                          loss=epoch_loss, lr=float(optimizer.param_groups[0]["lr"]),
                          epoch_seconds=per_epoch,
                          eta_seconds=per_epoch * (int(epochs) - epoch - 1))
            if checkpointer is not None:
                checkpointer.epoch_end(epoch + 1, int(epochs), lambda: snapshot(epoch + 1))

        self.context.synchronize()
        result.seconds = previous_seconds + (time.perf_counter() - start)
        if self.device.type == "cuda":
            result.peak_memory_mb = torch.cuda.max_memory_allocated(self.device) / 1024 ** 2
            result.peak_reserved_mb = torch.cuda.max_memory_reserved(self.device) / 1024 ** 2
        if checkpointer is not None:
            checkpointer.finish({"model": module.state_dict(), "history": result.history,
                                 "seconds": result.seconds, "samples": result.samples,
                                 "peak_memory_mb": result.peak_memory_mb})
            self._log(f"{name}: complete in {result.seconds:.1f} s", stage=name,
                      kind="stage_done", seconds=result.seconds)
        return result

    def _log(self, message: str, **fields) -> None:
        """Queue-backed when a logger is attached, plain print otherwise."""
        text = f"{self.log_prefix}{message}"
        if self.logger is not None:
            self.logger.event(text, **fields)
        else:
            print(text, flush=True)

    # ------------------------------------------------------------------ #
    # stages
    # ------------------------------------------------------------------ #
    def train_cropnet(self, cache: SliceCache,
                      batch_transform: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
                      ) -> StageResult:
        if cache.full_image is None or cache.crop_target is None:
            return StageResult("crop")
        return self._run_stage(
            "crop", self.models["crop"], cache.full_image, cache.crop_target,
            lambda out, y: binary_segmentation_loss(out, y),
            self.config.train.epochs_crop, self.config.train.batch_size_myo,
            self.config.train.lr_myo, batch_transform=batch_transform)

    def _aux_dropout(self, name: str):
        """Stage 11a: modality dropout of the C0 / T2 / flag channels (``None`` when the switch is off)."""
        if not aux_enabled():
            return None
        generator = torch.Generator()
        generator.manual_seed(self.config.seed + zlib.crc32(b"auxdrop" + name.encode()) % 10_000)
        return lambda x, y, index: (modality_dropout(x, generator, first=1), y)

    def train_myocardium(self, cache: SliceCache) -> StageResult:
        scar_weight = float(getattr(self.config.train, "myo_scar_weight", 1.0))
        if scar_weight != 1.0:
            # the full class target goes through augmentation, so scar pixels stay aligned
            return self._run_stage(
                "myo", self.models["myo"], cache.roi_image, cache.target,
                lambda out, y: dice_cross_entropy_scar_weighted(out, y, scar_weight),
                self.config.train.epochs_myo, self.config.train.batch_size_myo,
                self.config.train.lr_myo, batch_transform=self._aux_dropout("myo"))
        return self._run_stage(
            "myo", self.models["myo"], cache.roi_image, cache.binary_target(),
            lambda out, y: dice_cross_entropy(out, y),
            self.config.train.epochs_myo, self.config.train.batch_size_myo,
            self.config.train.lr_myo, batch_transform=self._aux_dropout("myo"))

    @torch.no_grad()
    def scar_inputs(self, cache: SliceCache, spacing: Sequence[float] | None = None,
                    batch_size: int = 256, override: torch.Tensor | None = None) -> torch.Tensor:
        """Build ``(N, 3, S, S)`` ScarSegNet inputs from the frozen MyoSegNet.

        The myocardium probability and its distance map are produced once, in
        large batches, entirely on the device.  The CPU pipeline does the same
        thing one slice at a time through SciPy.
        """
        myo = self.models["myo"].eval()
        step = tuple(spacing) if spacing is not None else (1.0, 1.0)
        chunks: list[torch.Tensor] = []
        for start in range(0, len(cache), batch_size):
            roi = cache.roi_image[start:start + batch_size]
            with self.context.autocast():
                probability = torch.softmax(myo(roi).float(), dim=1)[:, 1:2]
            probability = probability.float()
            if override is not None:          # coupling 'crossfit': channel from half-models
                probability = override[start:start + batch_size].float()
            chunks.append(torch.cat([roi, myo_channels(probability, step)], dim=1))
        return torch.cat(chunks, dim=0)

    def train_scar(self, cache: SliceCache, scar_input: torch.Tensor) -> StageResult:
        weights = self.class_weights
        evidence = float(self.config.loss.evidence_penalty)
        fibro_weights = tuple(self.config.loss.fibroseg_weights)
        legacy = bool(self.config.loss.legacy_dice_ce)
        spacing = (1.0, 1.0)
        sample_weights = self._hard_negative_sampler(scar_input, cache.target)
        fp_weight = float(getattr(self.config.loss, "fp_penalty", 0.0))
        fp_topk = int(getattr(self.config.loss, "fp_topk", 32))
        fp_scope = str(getattr(self.config.loss, "fp_scope", "scar_free_slices"))
        extras: tuple[torch.Tensor, ...] = ()
        if fp_weight > 0 and fp_scope == "normal_patients":
            # a slice belongs to a normal patient if none of that patient's slices has scar
            has_scar = (cache.target >= 2).flatten(1).any(dim=1)
            patients = int(cache.case_index.max()) + 1
            scar_slices = torch.zeros(patients, dtype=torch.long, device=has_scar.device)
            scar_slices.index_add_(0, cache.case_index, has_scar.long())
            extras = (scar_slices[cache.case_index] == 0,)
            self._log(f"scar: false-scar penalty on normal patients' slices only "
                      f"({int(extras[0].sum())} of {len(extras[0])} slices)",
                      stage="scar", kind="info")
        elif fp_scope not in ("scar_free_slices", "normal_patients"):
            raise ValueError(f"unknown fp_scope {fp_scope!r}")

        band = int(getattr(self.config.loss, "scar_band_ignore", 0))              # stage 11c-B
        transmural = float(getattr(self.config.loss, "transmural_weight", 0.0))   # stage 11c-T
        kl_mode = str(getattr(self.config.loss, "dirichlet_kl", "full"))
        anneal = int(getattr(self.config.loss, "kl_anneal_epochs", 0))
        elog_weight = float(getattr(self.config.loss, "expected_log_weight", 0.0))
        soft_sigma = float(getattr(self.config.loss, "scar_soft_sigma", 0.0))     # stage 11e (dsoft)
        current = {"epoch": 0}
        if soft_sigma > 0 and (kl_mode != "misleading" or band > 0 or transmural > 0 or legacy or fp_weight > 0):
            raise ValueError("scar_soft_sigma is the stage-11e objective: misleading KL, no band / transmural / fp terms")
        if (band > 0 or transmural > 0) and (kl_mode != "full" or anneal > 0 or elog_weight > 0 or legacy):
            raise ValueError("scar_band_ignore / transmural_weight are implemented for the standard fibroseg loss only")
        if kl_mode != "full" or anneal > 0 or elog_weight > 0:
            # the per-epoch sampler hook also tells the loss which epoch it is (KL annealing)
            inner = sample_weights

            def sample_weights(epoch: int, inner=inner):
                current["epoch"] = int(epoch)
                return inner(epoch) if inner is not None else None

        def loss_fn(output: dict[str, torch.Tensor], y: torch.Tensor,
                    normal_slice: torch.Tensor | None = None) -> torch.Tensor:
            if soft_sigma > 0:
                scale = min(1.0, current["epoch"] / anneal) if anneal > 0 else 1.0
                total, _ = fibroseg_energy_soft(output, y, soft_sigma, spacing, weights, fibro_weights,
                                                kl_scale=scale, expected_log_weight=elog_weight)
                return total
            if kl_mode != "full" or anneal > 0 or elog_weight > 0:
                scale = min(1.0, current["epoch"] / anneal) if anneal > 0 else 1.0
                total, _ = fibroseg_energy(output, y, spacing, weights, fibro_weights, kl_mode=kl_mode,
                                           kl_scale=scale, expected_log_weight=elog_weight)
                return total
            if legacy:
                # Objective of the archived CPU run, kept for a like-for-like comparison.
                return (dice_cross_entropy(output["logits"], y, weights)
                        + evidence * (output["alpha"] - 1).mean())
            total, _ = fibroseg_energy(output, scar_boundary_ignore(y, band) if band > 0 else y, spacing, weights,
                                       fibro_weights)
            if transmural > 0:
                total = total + transmural * transmural_ray_loss(output["probs"], y)
            if fp_weight > 0:
                total = total + fp_weight * false_scar_penalty(output["probs"], y, fp_topk,
                                                               slice_mask=normal_slice)
            return total

        return self._run_stage(
            "scar", self.models["scar"], scar_input, cache.target, loss_fn,
            self.config.train.epochs_scar, self.config.train.batch_size_scar,
            self.config.train.lr_scar, extras=extras, intensity_channels=1,
            sample_weights=sample_weights, batch_transform=self._aux_dropout("scar"))

    def _hard_negative_sampler(self, scar_input: torch.Tensor, target: torch.Tensor):
        """Online hard negative mining for ScarSegNet, or ``None`` when switched off.

        After ``hnm_warmup`` epochs, and every ``hnm_every`` epochs after that, the
        current network (eval mode, no augmentation) scores every training slice
        without ground-truth scar by the mean of its ``hnm_topk`` largest scar
        probabilities; batches are then drawn with replacement with weights
        ``1 + hnm_gamma * hardness``.  Slices with scar keep weight 1.
        """
        gamma = float(getattr(self.config.train, "hnm_gamma", 0.0))
        if gamma <= 0:
            return None
        warmup = int(self.config.train.hnm_warmup)
        every = max(1, int(self.config.train.hnm_every))
        top_k = int(self.config.train.hnm_topk)
        negative = ~(target >= 2).flatten(1).any(dim=1)
        module = self.models["scar"]
        state: dict = {"weights": None}

        @torch.no_grad()
        def mine() -> torch.Tensor:
            module.eval()
            hardness = []
            for start in range(0, scar_input.shape[0], 64):
                x = scar_input[start:start + 64]
                if self.memory_format == torch.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                with self.context.autocast():
                    probs = module(x)["probs"]
                scar = probs[:, 2:].float().sum(dim=1).flatten(1)
                hardness.append(scar.topk(min(top_k, scar.shape[1]), dim=1).values.mean(dim=1))
            module.train()
            hard = torch.cat(hardness) * negative.float()
            return 1.0 + gamma * hard

        def weights(epoch: int) -> torch.Tensor | None:
            if epoch < warmup:
                return None
            if state["weights"] is None or (epoch - warmup) % every == 0:
                state["weights"] = mine()
                w = state["weights"]
                self._log(f"scar: hard negatives mined at epoch {epoch + 1}: "
                          f"{int((w > 1 + gamma / 2).sum())} slices with hardness > 0.5, "
                          f"mean weight {float(w.mean()):.3f}", stage="scar", kind="hnm",
                          epoch=epoch + 1)
            return state["weights"]

        return weights

    def train_controls(self, cache: SliceCache) -> dict[str, StageResult]:
        """Three symmetric baselines on the same split, ROI and budget."""
        results: dict[str, StageResult] = {}
        if not self.config.train.train_controls:
            return results
        weights = self.class_weights
        for key, inputs in (("b2", cache.roi_image), ("ba", cache.roi_image),
                            ("b25", cache.context)):
            if key not in self.models:      # a run may train a subset of the controls
                continue
            results[key] = self._run_stage(
                key, self.models[key], inputs, cache.target,
                lambda out, y: dice_cross_entropy(out, y, weights),
                self.config.train.epochs_baseline, self.config.train.batch_size_baseline,
                self.config.train.lr_baseline,
                intensity_channels=int(inputs.shape[1]))
        return results

    # ------------------------------------------------------------------ #
    def set_source_sampling(self, cache: SliceCache) -> None:
        """Per-slice draw weights for ``config.train.source_sampling``.

        ``"permutation"`` keeps the old rule (``source_weights = None``).  The two
        other rules draw ``len(cache)`` slices per epoch with replacement, so the
        number of updates is unchanged: ``"natural"`` uniformly over slices (each
        dataset in proportion to its slices), ``"balanced"`` with weight
        ``1 / (2 n_d)`` for a slice of dataset ``d`` (half of the draws per dataset).
        """
        rule = str(getattr(self.config.train, "source_sampling", "permutation"))
        if rule == "permutation":
            self.source_weights = None
            return
        dataset = getattr(cache, "dataset_index", None)
        if dataset is None:
            raise ValueError("source sampling needs a PhysicalCache (dataset_index)")
        dataset = dataset.detach().cpu()
        if rule == "natural":
            weights = torch.ones(len(dataset), dtype=torch.float64)
        elif rule == "balanced":
            counts = torch.bincount(dataset, minlength=2).double()
            present = int((counts > 0).sum())
            weights = 1.0 / (present * counts[dataset])
        else:
            raise ValueError(f"unknown source_sampling {rule!r}")
        self.source_weights = weights
        share = [float(weights[dataset == d].sum() / weights.sum()) for d in (0, 1)]
        self._log(f"source sampling {rule}: {len(dataset)} slices, expected share of draws "
                  f"EMIDEC {share[0]:.3f} / MyoPS {share[1]:.3f}", kind="info")

    def fit(self, cache: SliceCache) -> dict[str, StageResult]:
        """Run the full cascade in order and return per-stage results."""
        self.set_source_sampling(cache)
        results: dict[str, StageResult] = {}
        crop = self.train_cropnet(cache)
        if crop.history:
            results["crop"] = crop
        results["myo"] = self.train_myocardium(cache)
        scar_input = self.scar_inputs(cache)
        results["scar"] = self.train_scar(cache, scar_input)
        results.update(self.train_controls(cache))
        return results
