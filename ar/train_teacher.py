"""Pretrain a separate conditional non-AR 3D flow teacher for each translation task."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

from streamrefine.config import TASKS, ConfigError, apply_overrides, resolve_config
from streamrefine.paths import resolve_path_string


CONFIGS = Path(__file__).resolve().parent / "configs" / "streamrefine"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--task", choices=[*TASKS, "all"], help="One directional task, or all sequentially.")
    select.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--output-root", type=Path, help="Each job writes to ROOT/DATASET/PAIR/")
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--latent-stats", type=Path)
    parser.add_argument("--latent-stats-manifest", type=Path)
    parser.add_argument("--no-auto-latent-stats", action="store_true")
    parser.add_argument("--preprocessing-config", type=Path)
    parser.add_argument("--resume", type=Path, help="Full pretraining checkpoint for one task")
    parser.add_argument("--no-auto-resume", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--print-config", action="store_true", help="Show resolved jobs without opening data")
    return parser


def resolve_task_config(args: argparse.Namespace, pair: str) -> dict:
    dataset = TASKS[pair]
    overrides = apply_overrides({}, args.overrides)
    if {"pair", "dataset"} & overrides.get("data", {}).keys():
        raise ConfigError("Use --task to select the dataset and the ordered pair")
    paths = {
        "data.train_manifest": args.train_manifest,
        "data.val_manifest": args.val_manifest,
        "data.preprocessing_config": args.preprocessing_config,
        "latent.stats_path": args.latent_stats,
    }
    if args.task == "all" and (
        args.resume or args.latent_stats_manifest or any(paths.values())
        or {"train_manifest", "val_manifest", "preprocessing_config"} & overrides.get("data", {}).keys()
        or "stats_path" in overrides.get("latent", {})
    ):
        raise ConfigError("Use a single --task for explicit manifests, statistics or --resume")
    config = resolve_config(
        base_path=CONFIGS / "base.yaml",
        dataset_path=CONFIGS / "datasets" / f"{dataset}.yaml",
        variant="fixed_k",
        post_training_path=CONFIGS / "teacher.yaml",
        overrides=args.overrides,
        explicit={
            "data.pair": pair,
            "teacher.validation_source": "manifest" if args.val_manifest else None,
            "inference.use_ema": overrides.get("train", {}).get("ema"),
            "project.output_root": str(args.output_root) if args.output_root else None,
            **{key: str(value) for key, value in paths.items() if value is not None},
        },
        require_runtime_paths=True,
    )
    project = config["project"]
    if project.get("output_dir"):
        raise ConfigError("Use --output-root so each teacher has its own dataset/pair directory")
    project["output_dir"] = (Path(project["output_root"]).expanduser() / dataset / pair).as_posix()
    train, teacher = config["train"], config["teacher"]
    if ("dmd" in config or config["method"]["mode"] != "fixed_k"
            or config["method"]["policy_warmup_steps"] != 0
            or config["rollout"]["refinement_start"] != "noise"
            or config["rollout"]["k_max"] != 1 or config["rollout"]["inner_steps"] != 1):
        raise ConfigError("Teacher pretraining is single-state and does not run the AR or DMD policy")
    if config["benefit"]["translation_metric"] != "latent_mae" or any(
        config["losses"].get(name, 0) for name in ("latent_l1_weight", "stop_weight")
    ) or config["losses"]["flow_weight"] != 1:
        raise ConfigError("Teacher pretraining uses only masked velocity MSE on latent pairs")
    if teacher["validation_source"] not in ("holdout", "manifest"):
        raise ConfigError("teacher.validation_source must be holdout or manifest")
    if type(teacher["holdout_fraction"]) not in (float, int) or not 0 < teacher["holdout_fraction"] < 1:
        raise ConfigError("teacher.holdout_fraction must lie in (0,1)")
    if type(teacher["validation_seed"]) is not int:
        raise ConfigError("teacher.validation_seed must be an integer")
    if config["inference"]["use_ema"] != train["ema"]:
        raise ConfigError("Teacher validation and export both follow train.ema")
    times = teacher["validation_times"]
    if not isinstance(times, list) or not times or any(
        type(t) not in (float, int) or not 0 < t < 1 for t in times
    ):
        raise ConfigError("teacher.validation_times must be a nonempty list of times in (0,1)")
    for key in ("learning_rate", "gradient_clip_norm"):
        if type(train[key]) not in (float, int) or not math.isfinite(train[key]) or train[key] <= 0:
            raise ConfigError(f"train.{key} must be finite and positive")
    if type(train["weight_decay"]) not in (float, int) or not math.isfinite(train["weight_decay"]) or train["weight_decay"] < 0:
        raise ConfigError("train.weight_decay must be finite and nonnegative")
    if train["ema"] and (type(train["ema_decay"]) not in (float, int) or not 0 < train["ema_decay"] < 1):
        raise ConfigError("train.ema_decay must lie in (0,1)")
    for key in ("warmup_steps", "max_steps", "grad_accumulation", "batch_size_per_gpu",
                "validate_every", "checkpoint_every", "log_every"):
        if type(train[key]) is not int or train[key] < 0:
            raise ConfigError(f"train.{key} must be a nonnegative integer")
    return config


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_tasks:
        for pair, dataset in TASKS.items():
            print(f"{dataset:10} {pair}")
        return
    try:
        tasks = list(TASKS) if args.task == "all" else [args.task]
        configs = [resolve_task_config(args, pair) for pair in tasks]
    except ConfigError as exc:
        parser.error(str(exc))
    if args.print_config:
        print(json.dumps(configs if args.task == "all" else configs[0], indent=2))
        return

    import torch
    from streamrefine.training.latent_stats import prepare_training_latent_stats
    from streamrefine.training.teacher import run_teacher_training

    owns_process_group = not torch.distributed.is_initialized()
    try:
        for config in configs:
            prepare_training_latent_stats(
                config, manifest_path=args.latent_stats_manifest,
                enabled=not args.no_auto_latent_stats,
            )
            resume = None if not args.resume else resolve_path_string(args.resume)
            run_teacher_training(
                config, explicit_resume=resume,
                auto_resume=not args.no_auto_resume and bool(config["train"]["auto_resume"]),
            )
    finally:
        if owns_process_group and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
