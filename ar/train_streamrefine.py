"""Distill a task-specific 3D teacher into Fixed-K Refine or StreamRefine."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Sequence
from streamrefine.config import TASKS, VARIANT_MODES, ConfigError, apply_overrides, resolve_config

AR_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config", type=Path, default=AR_ROOT / "configs/streamrefine/base.yaml"
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--task", choices=tuple(TASKS), help="Select the dataset and ordered translation pair.")
    select.add_argument(
        "--dataset-config",
        type=Path,
        help="Dataset YAML, defaults to BraTS 2024.",
    )
    parser.add_argument(
        "--variant", choices=tuple(VARIANT_MODES), default="fixed_k",
        help="Fixed-K Refine (default) or adaptive StreamRefine.",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--latent-stats", type=Path)
    parser.add_argument(
        "--latent-stats-manifest",
        type=Path,
        help="Full training modality-cache manifest for automatic statistics; defaults to cache_manifest_train.jsonl beside data.train_manifest.",
    )
    parser.add_argument(
        "--no-auto-latent-stats",
        action="store_true",
        help="Require existing latent statistics instead of generating them when missing.",
    )
    parser.add_argument("--preprocessing-config", type=Path)
    parser.add_argument("--vidtok-config", type=Path)
    parser.add_argument("--vidtok-checkpoint", type=Path)
    parser.add_argument(
        "--teacher-checkpoint", type=Path,
        help="Matching teacher_best.pt or teacher_last.pt. Required for training.",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-auto-resume", action="store_true")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Resolve and print configuration without importing ML dependencies or touching data.",
    )
    return parser


def resolve_args_config(args: argparse.Namespace) -> dict:
    root = AR_ROOT / "configs/streamrefine"
    dataset = TASKS[args.task] if args.task else "brats24"
    if args.task and {"dataset", "pair"} & apply_overrides({}, args.overrides).get("data", {}).keys():
        raise ConfigError("--task already selects both data.dataset and data.pair")
    if not args.print_config and args.teacher_checkpoint is None:
        raise ConfigError("--teacher-checkpoint is required for DMD training")
    explicit = {
        "data.pair": args.task,
        "dmd.teacher_checkpoint": str(args.teacher_checkpoint) if args.teacher_checkpoint else None,
        "project.output_dir": None if args.output_dir is None else str(args.output_dir),
        "data.train_manifest": None
        if args.train_manifest is None
        else str(args.train_manifest),
        "data.val_manifest": None
        if args.val_manifest is None
        else str(args.val_manifest),
        "latent.stats_path": None
        if args.latent_stats is None
        else str(args.latent_stats),
        "data.preprocessing_config": None
        if args.preprocessing_config is None
        else str(args.preprocessing_config),
        "vidtok.config": None
        if args.vidtok_config is None
        else str(args.vidtok_config),
        "vidtok.checkpoint": None
        if args.vidtok_checkpoint is None
        else str(args.vidtok_checkpoint),
        "train.auto_resume": False if args.no_auto_resume else None,
    }
    return resolve_config(
        base_path=args.base_config,
        dataset_path=args.dataset_config or root / "datasets" / f"{dataset}.yaml",
        variant=args.variant,
        post_training_path=root / "dmd.yaml",
        overrides=args.overrides,
        explicit=explicit,
        require_runtime_paths=not args.print_config,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = resolve_args_config(args)
    except ConfigError as exc:
        parser.error(str(exc))
    if args.print_config:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    if not Path(config["dmd"]["teacher_checkpoint"]).is_file():
        parser.error(f"DMD teacher checkpoint does not exist: {config['dmd']['teacher_checkpoint']}")
    from streamrefine.training.latent_stats import prepare_training_latent_stats

    prepare_training_latent_stats(
        config,
        manifest_path=args.latent_stats_manifest,
        enabled=not args.no_auto_latent_stats,
    )
    from streamrefine.training.trainer import run_training
    from streamrefine.paths import resolve_path_string

    run_training(
        config,
        explicit_resume=None
        if args.resume is None
        else Path(resolve_path_string(args.resume, base_dir=Path.cwd())),
    )


if __name__ == "__main__":
    main()
