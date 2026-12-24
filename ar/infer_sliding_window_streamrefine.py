"""Synchronized full-volume sliding-window StreamRefine inference."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from streamrefine.config import DATASET_PAIRS, VARIANT_MODES, ConfigError, resolve_config
from streamrefine.paths import resolve_path_string

CONFIGS = Path(__file__).resolve().parent / "configs" / "streamrefine"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, help="Override checkpoint model and rollout settings")
    parser.add_argument("--dataset-config", type=Path, help="Override the inferred dataset configuration")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        help="Trusted StreamRefine training checkpoint (best.pt or last.pt)",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--latent-stats", type=Path)
    parser.add_argument("--preprocessing-config", type=Path)
    parser.add_argument("--vidtok-config", type=Path)
    parser.add_argument("--vidtok-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--no-skip-completed", action="store_true")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Inspect settings without opening data. Passing --checkpoint also loads that trusted file.",
    )
    return parser


def _read_checkpoint(path: Path) -> dict:
    from streamrefine.inference.runner import _load_checkpoint

    return _load_checkpoint(resolve_path_string(path, base_dir=Path.cwd()))


def resolve_args_config(
    args: argparse.Namespace, *, checkpoint: Mapping[str, Any] | None = None
) -> dict:
    if checkpoint is None and args.checkpoint is not None:
        checkpoint = _read_checkpoint(args.checkpoint)
    dataset, variant = "brats24", "streamrefine"
    inherited = {}
    if checkpoint is not None:
        saved = checkpoint.get("resolved_config")
        if not isinstance(saved, Mapping) or "teacher" in saved:
            raise ConfigError("Inference needs a trained StreamRefine refiner checkpoint")
        dataset = saved["data"]["dataset"]
        mode = saved["method"]["mode"]
        variants = {mode_id: name for name, mode_id in VARIANT_MODES.items()}
        if dataset not in DATASET_PAIRS or mode not in variants:
            raise ConfigError("Unsupported checkpoint dataset or method")
        variant = variants[mode]

        # Rebuild local data and tokenizer paths from the release YAML files.
        # Training directories and DMD teacher weights are never needed here.
        if args.dataset_config is None:
            inherited["data"] = {"pair": saved["data"]["pair"]}
        inherited["method"] = saved["method"]
        inherited["benefit"] = {
            key: saved["benefit"][key]
            for key in ("lambda_anatomy", "lambda_compute", "translation_metric", "anatomy_metric")
            if key in saved["benefit"]
        }
        if args.base_config is None:
            inherited.update(
                model=saved["model"],
                rollout=saved["rollout"],
                validation={"fixed_k": saved["rollout"]["k_max"]},
                train={key: saved["train"][key] for key in ("precision", "ema")},
                inference={
                    key: value for key, value in saved["inference"].items()
                    if key != "output_dir"
                },
            )

    manifest_key = f"data.{args.split}_manifest"
    explicit = {
        manifest_key: None if args.manifest is None else str(args.manifest),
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
        "inference.output_dir": None
        if args.output_dir is None
        else str(args.output_dir),
    }
    return resolve_config(
        base_path=args.base_config or CONFIGS / "base.yaml",
        dataset_path=args.dataset_config or CONFIGS / "datasets" / f"{dataset}.yaml",
        variant=variant,
        inherited=inherited,
        overrides=args.overrides,
        explicit=explicit,
        require_runtime_paths=not args.print_config,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.print_config and args.checkpoint is None:
        parser.error("--checkpoint is required for inference")
    if args.max_cases is not None and args.max_cases <= 0:
        parser.error("--max-cases must be positive")
    try:
        checkpoint = _read_checkpoint(args.checkpoint) if args.checkpoint is not None else None
        config = resolve_args_config(args, checkpoint=checkpoint)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.print_config:
        print(json.dumps(config, indent=2, sort_keys=True))
        return
    from streamrefine.inference.runner import run_inference

    run_inference(
        config,
        checkpoint_path=Path(resolve_path_string(args.checkpoint, base_dir=Path.cwd())),
        checkpoint=checkpoint,
        split=args.split,
        max_cases=args.max_cases,
        skip_completed=not args.no_skip_completed,
    )


if __name__ == "__main__":
    main()
