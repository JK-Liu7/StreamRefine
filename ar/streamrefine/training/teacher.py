"""Task-specific non-autoregressive conditional 3D rectified-flow pretraining."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from streamrefine.data.augmentation import build_training_dataset
from streamrefine.generation.flow_scheduler import RectifiedFlowScheduler
from streamrefine.runtime import atomic_write_json, configure_precision, seed_everything
from . import trainer
from .checkpoint import (
    atomic_torch_save, build_compatibility_contract, capture_rng_state, checkpoint_payload,
    resolve_checkpoint_action, restore_rng_state, restore_training_checkpoint,
)
from .losses import per_case_masked


def build_teacher(config: Mapping[str, Any]) -> torch.nn.Module:
    """One full spatial state, source cross-attention, no history or step signal."""
    model = trainer.build_model(config)
    model.refinement_embedding.requires_grad_(False)
    model.refinement_embedding.weight.zero_()
    model.benefit_head.requires_grad_(False)
    return model


def teacher_loss(
    model, batch, *, noise=None, flow_time=None, sync_flow_time_across_ranks=False,
) -> torch.Tensor:
    """Per-volume MSE for u_t=(1-t)eps+t*y and v*=y-eps, conditional on x."""
    pair = RectifiedFlowScheduler().make_training_pair(
        batch["target_latent_model"].detach().float(), noise=noise, flow_time=flow_time,
        sync_flow_time_across_ranks=sync_flow_time_across_ranks,
    )
    valid = batch["valid_mask_latent_soft"].float()
    prediction = model(
        noisy_state=pair.noisy_state, source_state=batch["source_latent_model"].float(),
        flow_time=pair.flow_time, refinement_step=0, valid_mask=valid,
        global_coordinates=batch["global_coords_dhw"].float(),
    ).velocity.float()
    return per_case_masked((prediction - pair.velocity_target).square(), valid)


def _subject(row, dataset):
    for key in ("subject_id", "patient_id"):
        if row.get(key):
            return str(row[key])
    case = str(row.get("case_id") or row.get("group_id") or "").strip()
    if not case:
        raise ValueError("Each teacher training record needs a subject or case identifier")
    # Cache group_id identifies a scan. Group longitudinal visits by participant.
    if dataset == "brats24":
        match = re.fullmatch(r"(BraTS-(?:GLI|MET|PED)-\d{5})-\d{3}", case, re.I)
    elif dataset == "autopet":
        match = re.fullmatch(r"((?:fdg|psma)_[a-z0-9]+)_.+", case, re.I)
    else:
        match = None
    return match[1].lower() if match else case


def split_indices(rows, config, *, validation_rows=None):
    """Group visits before cropping. Paired directions with the same roster share a split."""
    options = config["teacher"]
    dataset = config["data"]["dataset"]
    subjects = [_subject(row, dataset) for row in rows]
    seed = f"{dataset}:{options['validation_seed']}:"

    def priority(identity):
        return hashlib.sha256((seed + identity).encode()).digest()

    if validation_rows is None:
        groups = set(subjects)
        if len(groups) < 2:
            raise ValueError("Teacher holdout needs at least two subjects or a separate --val-manifest")
        ordered = sorted(groups, key=priority)
        count = min(len(groups) - 1, math.ceil(len(groups) * options["holdout_fraction"]))
        held_out = set(ordered[:count])
        training = [i for i, s in enumerate(subjects) if s not in held_out]
        validation = [i for i, s in enumerate(subjects) if s in held_out]
        validation_rows = rows
    else:
        if set(subjects).intersection(_subject(row, dataset) for row in validation_rows):
            raise ValueError("Teacher training and validation manifests share subjects")
        training = list(range(len(rows)))
        validation = list(range(len(validation_rows)))
    if not training or not validation:
        raise ValueError("Teacher needs nonempty training and validation sets")
    # Avoid taking only the first site/cohort from an ordered manifest.
    validation.sort(key=lambda i: priority(str(validation_rows[i].get("case_id") or i)))
    return training, validation[:config["validation"]["max_cases"]]


def _collate(rows):
    return {
        key: torch.stack([row[key] for row in rows])
        for key in ("source_latent_model", "target_latent_model", "valid_mask_latent_soft", "global_coords_dhw")
    }


class _ResumeSampler(DistributedSampler):
    """Skip already-consumed indices without opening those volumes again."""
    offset = 0

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.offset, None)


def _loaders(config, world_size, rank):
    train, data = config["train"], config["data"]
    dataset = build_training_dataset(config, split="train")
    if config["teacher"]["validation_source"] == "holdout":
        validation = copy.copy(dataset)
        validation.training = False
        train_ids, val_ids = split_indices(dataset.dataset.data, config)
    else:
        validation = build_training_dataset(config, split="val")
        train_ids, val_ids = split_indices(
            dataset.dataset.data, config, validation_rows=validation.dataset.data,
        )
    training = Subset(dataset, train_ids)
    sampler = _ResumeSampler(training, world_size, rank, seed=train["seed"], drop_last=True)
    workers = int(data.get("num_workers", 4))
    # Loader iterator creation must not advance the diffusion/dropout RNG on resume.
    train_loader = DataLoader(
        training, batch_size=train["batch_size_per_gpu"], sampler=sampler, drop_last=True,
        num_workers=workers, persistent_workers=workers > 0 and data.get("persistent_workers", True),
        pin_memory=data.get("pin_memory", True), collate_fn=_collate,
        generator=torch.Generator().manual_seed(train["seed"] + rank),
    )
    if not len(train_loader):
        raise ValueError("Too few training subjects for this world size and train.batch_size_per_gpu")
    # No padding/duplication even when validation has fewer cases than workers.
    val_loader = DataLoader(
        Subset(validation, val_ids[rank::world_size]), batch_size=1, collate_fn=_collate,
        generator=torch.Generator().manual_seed(config["teacher"]["validation_seed"]),
    )
    return train_loader, val_loader, len(val_ids)


def _training_batches(loader, consumed):
    epoch, offset = divmod(consumed, len(loader))
    while True:
        loader.dataset.dataset.set_epoch(epoch)
        loader.sampler.set_epoch(epoch)
        loader.sampler.offset = offset * loader.batch_size
        yield from loader
        epoch += 1
        offset = 0


@torch.no_grad()
def _validate(model, ema, loader, options, autocast, device, world_size, rank):
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    with ema.average_parameters(model) if ema is not None else contextlib.nullcontext():
        model.eval()
        for index, row in enumerate(loader):
            batch = trainer._move_batch(row, device)
            # Same noise across times, checkpoints and world sizes for a given validation case.
            seed = options["validation_seed"] + index * world_size + rank
            target = batch["target_latent_model"]
            noise = torch.randn(target.shape, device=device, generator=torch.Generator(device=device).manual_seed(seed))
            for t in options["validation_times"]:
                with autocast():
                    losses = teacher_loss(model, batch, noise=noise, flow_time=t)
                totals[0] += losses.sum()
                totals[1] += losses.numel()
    model.train()
    if world_size > 1:
        torch.distributed.all_reduce(totals)
    value = float(totals[0] / totals[1])
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite teacher validation velocity MSE")
    return value


def teacher_export(model, ema, config, provenance, step):
    """Portable weights-only DMD input. Never serialize optimizer or AR-only parameters."""
    weights = model.state_dict() if ema is None else {**ema.shadow, **ema.nonfloating}
    return {
        "model": {k: v.detach().cpu() for k, v in weights.items()
                  if not k.startswith(("benefit_head.", "refinement_embedding."))},
        "dataset": config["data"]["dataset"], "pair": config["data"]["pair"],
        "prediction": "velocity", "time_direction": "noise_to_data",
        "model_geometry": config["model"], "provenance": provenance,
        "step": step, "use_ema": ema is not None,
    }


def run_teacher_training(config, *, explicit_resume=None, auto_resume=True):
    train, options, runtime = config["train"], config["teacher"], config["runtime"]
    world_size, rank, _, device = trainer._distributed_context(
        torch, runtime["device"], timeout_minutes=runtime["distributed_timeout_minutes"],
    )
    seed_everything(train["seed"] + rank, deterministic=runtime["deterministic"])
    autocast, _ = configure_precision(train["precision"], device)
    output = Path(config["project"]["output_dir"])
    provenance = trainer.latent_provenance(
        config, include_validation=options["validation_source"] == "manifest",
    )
    compatibility = build_compatibility_contract(config, provenance=provenance, world_size=world_size)
    compatibility["method_mode"] = "non_ar_teacher"
    action = resolve_checkpoint_action(
        output_dir=output, expected_compatibility=compatibility, explicit_resume=explicit_resume,
        auto_resume=auto_resume,
    )
    train_loader, val_loader, val_count = _loaders(config, world_size, rank)
    model = build_teacher(config).to(device)
    trainer._broadcast_model_parameters(model, world_size)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=train["learning_rate"], weight_decay=train["weight_decay"], betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, trainer.cosine_lr_factor(train))
    ema = trainer.ExponentialMovingAverage(model, train["ema_decay"]) if train["ema"] else None
    step, best = 0, None
    if action.path is not None:
        saved = restore_training_checkpoint(
            action.path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=None,
            ema=ema, expected_compatibility=compatibility,
        )
        step, best = saved["step"], saved["best_validation"]
        if world_size > 1:
            restore_rng_state(saved["rng_state_by_rank"][rank])
        del saved

    accumulation = train["grad_accumulation"]
    pair = config["data"]["pair"]
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output / "resolved_config.json", config)
        print(
            f"[teacher] {pair} train={len(train_loader.dataset)} val={val_count} "
            f"batch={world_size * accumulation * train_loader.batch_size} "
            f"step={step}/{train['max_steps']} output={output}", flush=True,
        )
    batches = _training_batches(train_loader, step * accumulation)
    model.train()
    while step < train["max_steps"]:
        lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        mse = torch.zeros((), device=device)
        for _ in range(accumulation):
            batch = trainer._move_batch(next(batches), device)
            with autocast():
                loss = teacher_loss(
                    model, batch, sync_flow_time_across_ranks=config["rollout"]["sync_flow_time_across_ranks"],
                ).mean() / accumulation
            loss.backward()
            mse += loss.detach()
        trainer._synchronize_gradients(model, world_size)
        norm = torch.nn.utils.clip_grad_norm_(params, train["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        step += 1
        final = step == train["max_steps"]
        validate = final or step % train["validate_every"] == 0
        improved = False
        metrics = {}
        if validate:
            value = _validate(model, ema, val_loader, options, autocast, device, world_size, rank)
            improved = best is None or value < best
            if improved:
                best = value
            metrics.update(val_velocity_mse=value, best_velocity_mse=best)
        if validate or step == 1 or step % train["log_every"] == 0:
            if world_size > 1:
                torch.distributed.all_reduce(mse)
            if rank == 0:
                metrics.update(step=step, velocity_mse=float(mse) / world_size, grad_norm=float(norm), lr=lr)
                line = json.dumps(metrics, allow_nan=False)
                print(f"[teacher][{pair}] {line}", flush=True)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
        if validate or step % train["checkpoint_every"] == 0:
            if world_size > 1:
                states = [None] * world_size
                torch.distributed.all_gather_object(states, capture_rng_state())
            if rank == 0:
                if improved or final:
                    export = teacher_export(model, ema, config, provenance, step)
                    if improved:
                        atomic_torch_save(export, output / "teacher_best.pt")
                    if final:
                        atomic_torch_save(export, output / "teacher_last.pt")
                    del export
                epoch, offset = divmod(step * accumulation, len(train_loader))
                payload = checkpoint_payload(
                    model=model, optimizer=optimizer, scheduler=scheduler, scaler=None, ema=ema,
                    step=step, epoch=epoch, best_validation=best, best_validation_metric="velocity_mse",
                    config=config, compatibility=compatibility, policy_state={"microbatch_in_epoch": offset},
                )
                if world_size > 1:
                    payload["rng_state_by_rank"] = states
                atomic_torch_save(payload, output / "latest.pt")
                del payload
            if world_size > 1:
                torch.distributed.barrier()
