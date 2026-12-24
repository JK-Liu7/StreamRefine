from __future__ import annotations
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__:
    from .config import resolve_path
    from .synthrad_datasets import datalist_has_paired_records
else:
    from config import resolve_path
    from synthrad_datasets import datalist_has_paired_records
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
DEFAULT_CACHE_DIR = (
    Path(__file__).resolve().parents[1]
    / "cache"
    / "vidtok_kl_noncausal_488_16chn"
    / "AutoPET"
)
DEFAULT_MODALITIES = ("CT", "PET")
MODALITY_SUFFIX = {"CT": "_0000", "PET": "_0001"}
DEFAULT_CROP_SIZE_HWD = (96, 96, 8)


@dataclass(frozen=True)
class AutoPETRecord:
    image: str
    label: str
    image_path: str
    label_path: str
    paired_image: str
    paired_image_path: str
    modality: str
    target_modality: str
    case_id: str
    dataset: str
    tracer: str
    split: str
    label_is_segmentation: bool


def _strip_nii_gz(name: str) -> str:
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def _case_id_from_path(path: Path) -> str:
    stem = _strip_nii_gz(path.name)
    for suffix in MODALITY_SUFFIX.values():
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _normalize_case_id(case_id: str) -> str:
    case_id = _strip_nii_gz(Path(str(case_id)).name)
    for suffix in MODALITY_SUFFIX.values():
        if case_id.endswith(suffix):
            return case_id[: -len(suffix)]
    return case_id


def _tracer_from_case_id(case_id: str) -> str:
    return case_id.split("_", 1)[0] if "_" in case_id else "unknown"


def read_datalist(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("training", "validation", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(f"Unsupported datalist format: {path}")


def write_datalist(
    records: Iterable[AutoPETRecord | dict[str, Any]], path: Path | str
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        asdict(record) if isinstance(record, AutoPETRecord) else dict(record)
        for record in records
    ]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def discover_autopet_cases(data_root: Path | str) -> dict[str, dict[str, Path]]:
    image_dir = Path(data_root) / "imagesTr"
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing AutoPET imagesTr directory: {image_dir}")
    cases: dict[str, dict[str, Path]] = {}
    for modality, suffix in MODALITY_SUFFIX.items():
        for path in sorted(image_dir.glob(f"*{suffix}.nii.gz")):
            cases.setdefault(_case_id_from_path(path), {})[modality] = path
    return {
        case_id: paths
        for case_id, paths in cases.items()
        if all((m in paths for m in DEFAULT_MODALITIES))
    }


def read_split_case_ids(
    data_root: Path, data_cfg: dict[str, Any], split: str
) -> list[str] | None:
    config_path = data_cfg.get("_config_path")
    split_path = resolve_path(
        data_cfg.get("splits_path") or data_root / "splits_final.json", config_path
    )
    if split_path is None or not split_path.exists():
        return None
    with split_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    fold = int(data_cfg.get("fold", 0))
    if isinstance(data, list):
        item = data[fold]
    elif isinstance(data, dict) and "splits" in data:
        item = data["splits"][fold]
    elif isinstance(data, dict):
        item = data
    else:
        raise ValueError(f"Unsupported AutoPET split file format: {split_path}")
    key = "val" if split in {"val", "validation"} else split
    values = item.get(key) or item.get("validation" if key == "val" else key)
    if values is None:
        return None
    return sorted((_normalize_case_id(value) for value in values))


def sample_case_ids(
    case_ids: Sequence[str], val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    case_ids = sorted(case_ids)
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    val_count = max(1, math.ceil(len(case_ids) * val_fraction))
    return (sorted(case_ids[val_count:]), sorted(case_ids[:val_count]))


def cases_to_records(
    cases: dict[str, dict[str, Path]],
    data_root: Path,
    case_ids: Sequence[str],
    split: str,
) -> list[AutoPETRecord]:
    records: list[AutoPETRecord] = []
    for case_id in sorted(case_ids):
        if case_id not in cases:
            continue
        for modality in DEFAULT_MODALITIES:
            image_path = cases[case_id][modality]
            target_modality = next(
                (other for other in DEFAULT_MODALITIES if other != modality)
            )
            target_path = cases[case_id][target_modality]
            records.append(
                AutoPETRecord(
                    image=str(image_path),
                    label=str(target_path),
                    image_path=str(image_path),
                    label_path=str(target_path),
                    paired_image=str(target_path),
                    paired_image_path=str(target_path),
                    modality=modality,
                    target_modality=target_modality,
                    case_id=case_id,
                    dataset="AutoPET",
                    tracer=_tracer_from_case_id(case_id),
                    split=split,
                    label_is_segmentation=False,
                )
            )
    return records


def maybe_prepare_datalists(
    cfg: dict[str, Any], rebuild: bool = False
) -> tuple[Path, Path]:
    config_path = cfg.get("_config_path")
    data_cfg = dict(cfg["data"])
    data_cfg["_config_path"] = config_path
    train_path = resolve_path(data_cfg["train_datalist"], config_path)
    val_path = resolve_path(data_cfg["val_datalist"], config_path)
    assert train_path is not None and val_path is not None
    paired_image_key = data_cfg.get("paired_image_key", "paired_image")
    if (
        train_path.exists()
        and val_path.exists()
        and (not rebuild)
        and datalist_has_paired_records(train_path, paired_image_key)
        and datalist_has_paired_records(val_path, paired_image_key)
    ):
        return (train_path, val_path)
    data_root = resolve_path(data_cfg.get("data_root", DEFAULT_DATA_ROOT), config_path)
    if data_root is None:
        raise ValueError("data.data_root is required.")
    cases = discover_autopet_cases(data_root)
    train_ids = read_split_case_ids(data_root, data_cfg, "train")
    val_ids = read_split_case_ids(data_root, data_cfg, "val")
    if train_ids is None or val_ids is None:
        train_ids, val_ids = sample_case_ids(
            list(cases),
            val_fraction=float(data_cfg.get("val_fraction", 0.2)),
            seed=int(cfg.get("experiment", {}).get("seed", 42)),
        )
    write_datalist(cases_to_records(cases, data_root, train_ids, "train"), train_path)
    write_datalist(cases_to_records(cases, data_root, val_ids, "val"), val_path)
    return (train_path, val_path)


def load_configured_datalists(
    cfg: dict[str, Any], rebuild: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_path, val_path = maybe_prepare_datalists(cfg, rebuild=rebuild)
    return (read_datalist(train_path), read_datalist(val_path))
