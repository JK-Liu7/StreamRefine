"""Build a benefit-calibration artifact from explicitly named fixed-K trajectory JSONL.

No dataset, cache, checkpoint, or output directory is searched.  Every trajectory
input and the cache-provenance JSON must be supplied explicitly on the command line.
"""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Mapping, Sequence

AR_ROOT = Path(__file__).resolve().parents[1]
if str(AR_ROOT) not in sys.path:
    sys.path.insert(0, str(AR_ROOT))
from streamrefine.training.anatomy import (
    anatomy_metric_contract,
    anatomy_metric_contract_fingerprint,
)
from streamrefine.training.translation import translation_metric_identity
from streamrefine.data.anatomy_mask import (
    anatomy_mask_contract,
    anatomy_mask_contract_fingerprint,
    canonical_anatomy_mask_policy,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory-jsonl",
        type=Path,
        action="append",
        required=True,
        help="Explicit fixed-horizon JSONL file. Repeat for shards; directories and automatic discovery are rejected.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset", required=True, choices=("brats24", "synthrad", "autopet")
    )
    parser.add_argument("--source-modality", required=True)
    parser.add_argument(
        "--translation-metric",
        choices=("latent_mae",),
        default="latent_mae",
        help="L_k definition recorded in every input trajectory; latent runs require latent_mae.",
    )
    parser.add_argument("--target-modality", required=True)
    parser.add_argument(
        "--anatomy-metric",
        required=True,
        choices=("pir",),
        help="Exact anatomy proxy used to produce every anatomy_loss value.",
    )
    parser.add_argument(
        "--split", required=True, help="Calibration split recorded in every row."
    )
    parser.add_argument("--k-max", type=int, required=True)
    parser.add_argument("--fixed-horizon-checkpoint-identity", required=True)
    parser.add_argument("--latent-statistics-identity", required=True)
    parser.add_argument(
        "--cache-provenance-json",
        type=Path,
        required=True,
        help="Explicit JSON object describing cache schema and provenance identities.",
    )
    parser.add_argument(
        "--metadata-json",
        type=Path,
        help="Optional explicit JSON object copied under artifact metadata.",
    )
    parser.add_argument("--quantile", type=float, default=0.75)
    parser.add_argument("--minimum-scale", type=float, default=1e-06)
    parser.add_argument("--seed", type=int, default=3407)
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping_fingerprint(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _explicit_file(path: Path, *, role: str, suffix: str | None = None) -> Path:
    candidate = path.expanduser()
    if candidate.is_dir():
        raise IsADirectoryError(
            f"{role} must be an explicit file, not a directory: {candidate}"
        )
    if suffix is not None and candidate.suffix.lower() != suffix:
        raise ValueError(f"{role} must use the {suffix} suffix: {candidate}")
    if not candidate.is_file():
        raise FileNotFoundError(f"{role} does not exist: {candidate}")
    return candidate.resolve()


def _load_json_mapping(
    path: Path, *, role: str, allow_empty: bool = False
) -> dict[str, Any]:
    explicit = _explicit_file(path, role=role, suffix=".json")
    try:
        value = json.loads(explicit.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{role} is not valid JSON: {explicit}") from exc
    if not isinstance(value, Mapping) or (not value and (not allow_empty)):
        qualifier = "a JSON object" if allow_empty else "a non-empty JSON object"
        raise ValueError(f"{role} must contain {qualifier}: {explicit}")
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{role} contains non-finite or non-JSON values") from exc
    return dict(value)


def _finite_vector(
    value: Any, *, field: str, path: Path, line_number: int, k_max: int
) -> list[float]:
    if not isinstance(value, list) or len(value) != k_max:
        raise ValueError(
            f"{path}:{line_number} {field} must be a list of exactly k_max={k_max} values"
        )
    result: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool):
            raise ValueError(f"{path}:{line_number} {field}[{index}] must be numeric")
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{path}:{line_number} {field}[{index}] must be numeric"
            ) from exc
        if not math.isfinite(number):
            raise ValueError(f"{path}:{line_number} {field}[{index}] must be finite")
        result.append(number)
    return result


def _state_vectors(row: Mapping[str, Any], *, path: Path, line_number: int, k_max: int):
    if "translation_losses" in row or "anatomy_losses" in row:
        return (
            _finite_vector(
                row.get("translation_losses"),
                field="translation_losses",
                path=path,
                line_number=line_number,
                k_max=k_max,
            ),
            _finite_vector(
                row.get("anatomy_losses"),
                field="anatomy_losses",
                path=path,
                line_number=line_number,
                k_max=k_max,
            ),
        )
    states = row.get("states")
    if not isinstance(states, list) or len(states) != k_max:
        raise ValueError(
            f"{path}:{line_number} requires translation_losses/anatomy_losses or exactly k_max={k_max} state objects"
        )
    translation: list[Any] = []
    anatomy: list[Any] = []
    for index, state in enumerate(states):
        if not isinstance(state, Mapping):
            raise ValueError(f"{path}:{line_number} states[{index}] must be an object")
        translation.append(state.get("translation_loss"))
        anatomy.append(state.get("anatomy_loss"))
    return (
        _finite_vector(
            translation,
            field="states[].translation_loss",
            path=path,
            line_number=line_number,
            k_max=k_max,
        ),
        _finite_vector(
            anatomy,
            field="states[].anatomy_loss",
            path=path,
            line_number=line_number,
            k_max=k_max,
        ),
    )


def _identity_from_row(row: Mapping[str, Any], name: str) -> Any:
    if name in row:
        return row[name]
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping):
        return metadata.get(name)
    return None


def _validate_row_identities(
    row: Mapping[str, Any], *, expected: Mapping[str, Any], path: Path, line_number: int
) -> None:
    for name, wanted in expected.items():
        actual = _identity_from_row(row, name)
        if actual is None:
            raise ValueError(
                f"{path}:{line_number} is missing fixed-horizon identity {name!r}"
            )
        if name in {"dataset", "source_modality", "target_modality", "split"}:
            matches = str(actual).strip().lower() == str(wanted).strip().lower()
        else:
            matches = actual == wanted
        if not matches:
            raise ValueError(
                f"{path}:{line_number} identity {name!r}={actual!r} does not match {wanted!r}"
            )


def _iter_rows(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, Mapping):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            yield (line_number, dict(value))


def _linear_quantile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted((float(value) for value in values))
    if not ordered:
        raise ValueError("cannot estimate a scale from no values")
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def robust_positive_scale(
    values: Sequence[float], *, quantile: float = 0.75, minimum: float = 1e-06
) -> float:
    """Stdlib equivalent of method.benefit.robust_positive_scale for offline use."""
    if not 0.5 <= float(quantile) < 1.0:
        raise ValueError("quantile must lie in [0.5, 1.0)")
    if not math.isfinite(float(minimum)) or float(minimum) <= 0.0:
        raise ValueError("minimum-scale must be finite and > 0")
    finite = [float(value) for value in values]
    if not finite or not all((math.isfinite(value) for value in finite)):
        raise ValueError("scale inputs must be non-empty and finite")
    center = statistics.median(finite)
    scale = _linear_quantile([abs(value - center) for value in finite], float(quantile))
    return max(float(scale), float(minimum))


def _load_lightweight_calibration_module():
    """Load calibration.py without executing method/__init__.py (which imports Torch)."""
    path = AR_ROOT / "streamrefine/method/calibration.py"
    name = "_streamrefine_offline_calibration"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load calibration implementation from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def calibrate(args: argparse.Namespace) -> dict[str, Any]:
    if args.k_max <= 0:
        raise ValueError("--k-max must be positive")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    source_modality = str(args.source_modality).strip().lower()
    target_modality = str(args.target_modality).strip().lower()
    split = str(args.split).strip().lower()
    if not source_modality or not target_modality or (not split):
        raise ValueError(
            "source modality, target modality, and split must be non-empty"
        )
    output_path = args.output.expanduser()
    if output_path.suffix.lower() != ".json":
        raise ValueError("--output must be an explicit .json artifact path")
    if output_path.is_dir():
        raise IsADirectoryError(
            f"--output must be a file, not a directory: {output_path}"
        )
    provenance_path = _explicit_file(
        args.cache_provenance_json, role="cache provenance", suffix=".json"
    )
    cache_provenance = _load_json_mapping(provenance_path, role="cache provenance")
    cache_provenance_fingerprint = _mapping_fingerprint(cache_provenance)
    metadata = (
        _load_json_mapping(args.metadata_json, role="metadata", allow_empty=True)
        if args.metadata_json is not None
        else {}
    )
    active_anatomy_contract = anatomy_metric_contract(args.anatomy_metric)
    translation_identity = translation_metric_identity(
        getattr(args, "translation_metric", "latent_mae")
    )
    active_anatomy_contract_fingerprint = anatomy_metric_contract_fingerprint(
        args.anatomy_metric
    )
    active_anatomy_mask_policy: str | None = None
    active_anatomy_mask_contract: dict[str, Any] | None = None
    active_anatomy_mask_contract_fingerprint: str | None = None
    if args.anatomy_metric == "pir":
        active_anatomy_mask_policy = canonical_anatomy_mask_policy(args.dataset)
        active_anatomy_mask_contract = anatomy_mask_contract(
            args.dataset, active_anatomy_mask_policy
        )
        active_anatomy_mask_contract_fingerprint = anatomy_mask_contract_fingerprint(
            args.dataset, active_anatomy_mask_policy
        )
    expected = {
        **translation_identity,
        "dataset": args.dataset,
        "source_modality": source_modality,
        "target_modality": target_modality,
        "split": split,
        "fixed_horizon_checkpoint_identity": args.fixed_horizon_checkpoint_identity,
        "latent_statistics_identity": args.latent_statistics_identity,
        "anatomy_metric": args.anatomy_metric,
        "anatomy_contract": active_anatomy_contract,
        "anatomy_contract_fingerprint": active_anatomy_contract_fingerprint,
        "k_max": args.k_max,
        "cache_provenance": cache_provenance,
        "cache_provenance_fingerprint": cache_provenance_fingerprint,
    }
    if args.anatomy_metric == "pir":
        expected.update(
            {
                "anatomy_mask_policy": active_anatomy_mask_policy,
                "anatomy_mask_contract": active_anatomy_mask_contract,
                "anatomy_mask_contract_fingerprint": active_anatomy_mask_contract_fingerprint,
            }
        )
    translation_values: list[float] = []
    anatomy_values: list[float] = []
    inputs: list[dict[str, Any]] = []
    trajectory_count = 0
    trajectory_contract_fingerprint: str | None = None
    anatomy_contract_fingerprint: str | None = None
    seen_case_ids: dict[str, tuple[Path, int]] = {}
    seen_paths: set[Path] = set()
    for supplied in args.trajectory_jsonl:
        path = _explicit_file(supplied, role="trajectory input", suffix=".jsonl")
        if path in seen_paths:
            raise ValueError(f"trajectory input was supplied more than once: {path}")
        seen_paths.add(path)
        row_count = 0
        for line_number, row in _iter_rows(path):
            _validate_row_identities(
                row, expected=expected, path=path, line_number=line_number
            )
            for count_name in ("pir_support_cell_count", "pir_valid_edge_count"):
                count_value = _identity_from_row(row, count_name)
                if isinstance(count_value, bool) or not isinstance(count_value, int):
                    raise ValueError(
                        f"{path}:{line_number} {count_name} must be a positive integer"
                    )
                count = int(count_value)
                if count <= 0:
                    raise ValueError(
                        f"{path}:{line_number} {count_name} must be a positive integer"
                    )
            raw_case_id = _identity_from_row(row, "case_id")
            if not isinstance(raw_case_id, str) or not raw_case_id.strip():
                raise ValueError(f"{path}:{line_number} is missing a non-empty case_id")
            case_id = raw_case_id.strip()
            previous = seen_case_ids.get(case_id)
            if previous is not None:
                raise ValueError(
                    f"{path}:{line_number} duplicates case_id {case_id!r} already seen at {previous[0]}:{previous[1]}"
                )
            seen_case_ids[case_id] = (path, line_number)
            row_contract = _identity_from_row(row, "trajectory_contract_fingerprint")
            if not isinstance(row_contract, str) or not row_contract.strip():
                raise ValueError(
                    f"{path}:{line_number} is missing trajectory_contract_fingerprint"
                )
            if trajectory_contract_fingerprint is None:
                trajectory_contract_fingerprint = row_contract.strip()
            elif trajectory_contract_fingerprint != row_contract.strip():
                raise ValueError(
                    f"{path}:{line_number} trajectory contract differs from earlier rows"
                )
            row_anatomy_contract = _identity_from_row(
                row, "anatomy_contract_fingerprint"
            )
            if (
                not isinstance(row_anatomy_contract, str)
                or not row_anatomy_contract.strip()
            ):
                raise ValueError(
                    f"{path}:{line_number} is missing anatomy_contract_fingerprint"
                )
            if anatomy_contract_fingerprint is None:
                anatomy_contract_fingerprint = row_anatomy_contract.strip()
            elif anatomy_contract_fingerprint != row_anatomy_contract.strip():
                raise ValueError(
                    f"{path}:{line_number} anatomy metric contract differs from earlier rows"
                )
            translation, anatomy = _state_vectors(
                row, path=path, line_number=line_number, k_max=args.k_max
            )
            translation_values.extend(translation)
            anatomy_values.extend(anatomy)
            trajectory_count += 1
            row_count += 1
        if row_count == 0:
            raise ValueError(f"trajectory input contains no JSON objects: {path}")
        inputs.append({"path": str(path), "sha256": _sha256(path), "rows": row_count})
    if trajectory_count == 0:
        raise ValueError("no fixed-horizon trajectories were supplied")
    calibration_module = _load_lightweight_calibration_module()
    case_roster_fingerprint = hashlib.sha256(
        json.dumps(
            sorted(seen_case_ids), separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
    ).hexdigest()
    estimator = {
        "name": "absolute_deviation_quantile",
        "quantile": float(args.quantile),
        "minimum": float(args.minimum_scale),
        "population": "all fixed-horizon state loss values",
        "interpolation": "linear",
    }
    metadata = {
        **metadata,
        **translation_identity,
        "trajectory_inputs": inputs,
        "trajectory_count": trajectory_count,
        "trajectory_case_roster_fingerprint": case_roster_fingerprint,
        "translation_value_count": len(translation_values),
        "anatomy_value_count": len(anatomy_values),
        "cache_provenance_input": {
            "path": str(provenance_path),
            "sha256": _sha256(provenance_path),
        },
        "cache_provenance_fingerprint": cache_provenance_fingerprint,
        "trajectory_contract_fingerprint": trajectory_contract_fingerprint,
        "anatomy_metric": args.anatomy_metric,
        "anatomy_contract": active_anatomy_contract,
        "anatomy_contract_fingerprint": anatomy_contract_fingerprint,
        "input_contract": "explicit_fixed_horizon_jsonl_v5_translation_bound",
    }
    if args.anatomy_metric == "pir":
        metadata.update(
            {
                "anatomy_mask_policy": active_anatomy_mask_policy,
                "anatomy_mask_contract": active_anatomy_mask_contract,
                "anatomy_mask_contract_fingerprint": active_anatomy_mask_contract_fingerprint,
            }
        )
    artifact = calibration_module.BenefitCalibration(
        **translation_identity,
        translation_scale=robust_positive_scale(
            translation_values, quantile=args.quantile, minimum=args.minimum_scale
        ),
        anatomy_scale=robust_positive_scale(
            anatomy_values, quantile=args.quantile, minimum=args.minimum_scale
        ),
        anatomy_metric=str(args.anatomy_metric),
        anatomy_contract=active_anatomy_contract,
        anatomy_contract_fingerprint=str(anatomy_contract_fingerprint),
        dataset=args.dataset,
        source_modality=source_modality,
        target_modality=target_modality,
        split=split,
        fixed_horizon_checkpoint_identity=str(args.fixed_horizon_checkpoint_identity),
        latent_statistics_identity=str(args.latent_statistics_identity),
        cache_provenance=cache_provenance,
        cache_provenance_fingerprint=cache_provenance_fingerprint,
        trajectory_contract_fingerprint=str(trajectory_contract_fingerprint),
        sample_count=trajectory_count,
        seed=int(args.seed),
        k_max=int(args.k_max),
        anatomy_mask_policy=active_anatomy_mask_policy,
        anatomy_mask_contract=active_anatomy_mask_contract,
        anatomy_mask_contract_fingerprint=active_anatomy_mask_contract_fingerprint,
        scale_estimator=estimator,
        metadata=metadata,
    )
    artifact = calibration_module.BenefitCalibration.from_mapping(artifact.to_dict())
    output = calibration_module.save_benefit_calibration(artifact, output_path)
    report = {
        "output": str(output.resolve()),
        "fingerprint": artifact.fingerprint,
        "sample_count": artifact.sample_count,
        "translation_scale": artifact.translation_scale,
        "anatomy_scale": artifact.anatomy_scale,
        "anatomy_metric": artifact.anatomy_metric,
        "anatomy_contract": active_anatomy_contract,
        "anatomy_contract_fingerprint": artifact.anatomy_contract_fingerprint,
        "trajectory_inputs": inputs,
        "trajectory_case_roster_fingerprint": case_roster_fingerprint,
    }
    if artifact.anatomy_metric == "pir":
        report.update(
            {
                "anatomy_mask_policy": artifact.anatomy_mask_policy,
                "anatomy_mask_contract": dict(artifact.anatomy_mask_contract or {}),
                "anatomy_mask_contract_fingerprint": artifact.anatomy_mask_contract_fingerprint,
            }
        )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = calibrate(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
