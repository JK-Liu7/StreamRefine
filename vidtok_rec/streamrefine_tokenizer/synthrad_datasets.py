from __future__ import annotations
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__:
    from .config import resolve_path
else:
    from config import resolve_path
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
DEFAULT_CACHE_DIR = (
    Path(__file__).resolve().parents[1]
    / "cache"
    / "vidtok_kl_noncausal_488_16chn"
    / "SynthRAD"
)
DEFAULT_ANATOMIES = ("AB", "HN", "TH")
DEFAULT_TASK_SPECS = {
    "Task1": {"modalities": {"CT": "ct.mha", "MRI": "mr.mha"}},
    "Task2": {"modalities": {"CT": "ct.mha", "CBCT": "cbct.mha"}},
}
DEFAULT_CROP_SIZE_HWD = (96, 96, 8)


@dataclass(frozen=True)
class SynthRADRecord:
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
    task: str
    anatomy: str
    split: str
    label_is_segmentation: bool = False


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
    records: Iterable[SynthRADRecord | dict[str, Any]], path: Path | str
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        asdict(record) if isinstance(record, SynthRADRecord) else dict(record)
        for record in records
    ]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def datalist_has_paired_records(
    path: Path | str, paired_image_key: str = "paired_image"
) -> bool:
    try:
        records = read_datalist(path)
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return False
    if not records:
        return False
    return all(
        (
            paired_image_key in record and "target_modality" in record
            for record in records
        )
    )


def _split_dir_candidates(task: str, split: str) -> list[str]:
    split = split.lower()
    if split == "train":
        return [f"synthRAD2025_{task}_Train", f"{task}_Train", f"{task}_train", "train"]
    return [
        f"synthRAD2025_{task}_Val",
        f"synthRAD2025_{task}_Validation",
        f"synthRAD2025_{task}_Valid",
        f"{task}_Val",
        f"{task}_Validation",
        f"{task}_val",
        f"{task}_valid",
        "val",
        "validation",
    ]


def _task_roots(
    data_root: Path, task: str, split: str, data_cfg: dict[str, Any]
) -> list[Path]:
    configured = data_cfg.get("split_dirs", {}).get(split, {}).get(task)
    candidates = [configured] if configured else _split_dir_candidates(task, split)
    roots: list[Path] = []
    for candidate in candidates:
        if not candidate:
            continue
        base = Path(candidate)
        root = base if base.is_absolute() else data_root / base
        if (root / task).exists():
            roots.append(root / task)
        elif root.exists():
            roots.append(root)
    return roots


def discover_synthrad_records(
    data_root: Path | str, split: str, data_cfg: dict[str, Any]
) -> list[SynthRADRecord]:
    root = Path(data_root)
    tasks = tuple(data_cfg.get("tasks", DEFAULT_TASK_SPECS.keys()))
    anatomies = tuple(data_cfg.get("anatomies", DEFAULT_ANATOMIES))
    requested_modalities = set(data_cfg.get("modalities", ()))
    records: list[SynthRADRecord] = []
    for task in tasks:
        if task not in DEFAULT_TASK_SPECS:
            raise ValueError(f"Unsupported SynthRAD task: {task}")
        task_modalities = DEFAULT_TASK_SPECS[task]["modalities"]
        if len(task_modalities) != 2:
            raise ValueError(
                f"SynthRAD paired preprocessing expects exactly two modalities for {task}."
            )
        found_for_task = False
        for task_root in _task_roots(root, task, split, data_cfg):
            for anatomy in anatomies:
                anatomy_dir = task_root / anatomy
                if not anatomy_dir.exists():
                    continue
                for case_dir in sorted(
                    (path for path in anatomy_dir.iterdir() if path.is_dir())
                ):
                    paths = {
                        modality: case_dir / filename
                        for modality, filename in task_modalities.items()
                    }
                    if not all((path.exists() for path in paths.values())):
                        continue
                    for modality, image_path in paths.items():
                        if (
                            requested_modalities
                            and modality not in requested_modalities
                        ):
                            continue
                        target_modality = next(
                            (other for other in paths if other != modality)
                        )
                        target_path = paths[target_modality]
                        records.append(
                            SynthRADRecord(
                                image=str(image_path),
                                label=str(target_path),
                                image_path=str(image_path),
                                label_path=str(target_path),
                                paired_image=str(target_path),
                                paired_image_path=str(target_path),
                                modality=modality,
                                target_modality=target_modality,
                                case_id=case_dir.name,
                                dataset="SynthRAD",
                                task=task,
                                anatomy=anatomy,
                                split=split,
                                label_is_segmentation=False,
                            )
                        )
                        found_for_task = True
            if found_for_task:
                break
    if not records:
        raise FileNotFoundError(f"No SynthRAD {split} records found under {root}")
    return sorted(
        records, key=lambda item: (item.task, item.anatomy, item.case_id, item.modality)
    )


def split_records_by_case(
    records: Sequence[SynthRADRecord], val_fraction: float, seed: int
) -> tuple[list[SynthRADRecord], list[SynthRADRecord]]:
    grouped: dict[tuple[str, str, str], list[SynthRADRecord]] = {}
    for record in records:
        grouped.setdefault((record.task, record.anatomy, record.case_id), []).append(
            record
        )
    keys = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)
    val_count = max(1, math.ceil(len(keys) * val_fraction))
    val_keys = set(keys[:val_count])
    train: list[SynthRADRecord] = []
    val: list[SynthRADRecord] = []
    for key in sorted(keys):
        (val if key in val_keys else train).extend(grouped[key])
    return (train, val)


def maybe_prepare_datalists(
    cfg: dict[str, Any], rebuild: bool = False
) -> tuple[Path, Path]:
    config_path = cfg.get("_config_path")
    data_cfg = cfg["data"]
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
    train_records = discover_synthrad_records(data_root, "train", data_cfg)
    try:
        val_records = discover_synthrad_records(data_root, "val", data_cfg)
    except FileNotFoundError:
        train_records, val_records = split_records_by_case(
            train_records,
            val_fraction=float(data_cfg.get("val_fraction", 0.2)),
            seed=int(cfg.get("experiment", {}).get("seed", 42)),
        )
    write_datalist(train_records, train_path)
    write_datalist(val_records, val_path)
    return (train_path, val_path)


def load_configured_datalists(
    cfg: dict[str, Any], rebuild: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_path, val_path = maybe_prepare_datalists(cfg, rebuild=rebuild)
    return (read_datalist(train_path), read_datalist(val_path))
