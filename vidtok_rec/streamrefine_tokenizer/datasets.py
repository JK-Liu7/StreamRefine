from __future__ import annotations
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__:
    from .config import PACKAGE_ROOT, resolve_path
else:
    from config import PACKAGE_ROOT, resolve_path
DEFAULT_BRATS_COHORTS = ("BraTS24-GLI", "BraTS24-MET", "BraTS24-PED")
DEFAULT_BRATS_MODALITIES = ("t1c", "t1n", "t2f", "t2w")
DEFAULT_FULL_SPATIAL_SIZE_HWD = (256, 256, 128)
DEFAULT_CROP_SIZE_HWD = (256, 256, 16)
DEFAULT_PERSISTENT_CACHE_DIR = (
    PACKAGE_ROOT / "cache" / "vidtok_kl_noncausal_488_16chn" / "BraTS24"
)


@dataclass(frozen=True)
class MedicalVolumeRecord:
    image: str
    label: str
    image_path: str
    label_path: str
    modality: str
    case_id: str
    dataset: str
    cohort: str = ""


def read_datalist(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("training", "validation", "data"):
            if key in data and isinstance(data[key], list):
                return data[key]
    raise ValueError(f"Unsupported datalist format: {path}")


def write_datalist(
    records: Iterable[MedicalVolumeRecord | dict[str, Any]], path: Path | str
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        asdict(item) if isinstance(item, MedicalVolumeRecord) else dict(item)
        for item in records
    ]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def _strip_nii_gz(name: str) -> str:
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def _sample_id_from_image(path: Path, modality: str) -> str:
    stem = _strip_nii_gz(path.name)
    suffix = f"-{modality}"
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def _label_name_candidates(case_id: str) -> list[str]:
    return [
        f"{case_id}-seg.nii.gz",
        f"{case_id}-seg.nii",
        f"{case_id}_seg.nii.gz",
        f"{case_id}_seg.nii",
        f"{case_id}.nii.gz",
        f"{case_id}.nii",
    ]


def discover_brats_label_path(
    data_root: Path, cohort: str, case_id: str, explicit_label_dir: Path | None = None
) -> Path | None:
    label_dirs: list[Path] = []
    if explicit_label_dir is not None:
        label_dirs.append(explicit_label_dir)
    cohort_dir = data_root / cohort
    label_dirs.extend(
        (
            cohort_dir / name
            for name in (
                "Labels",
                "labels",
                "Label",
                "label",
                "Segmentation",
                "Segmentations",
                "segmentations",
                "Seg",
                "seg",
                "Masks",
                "masks",
            )
        )
    )
    for label_dir in label_dirs:
        if not label_dir.exists():
            continue
        for name in _label_name_candidates(case_id):
            candidate = label_dir / name
            if candidate.exists():
                return candidate
    if cohort_dir.exists():
        for pattern in (
            f"**/{case_id}-seg.nii.gz",
            f"**/{case_id}_seg.nii.gz",
            f"**/{case_id}*seg*.nii.gz",
        ):
            matches = sorted(cohort_dir.glob(pattern))
            if matches:
                return matches[0]
    return None


def discover_brats24_records(
    data_root: Path | str,
    cohorts: Sequence[str] = DEFAULT_BRATS_COHORTS,
    modalities: Sequence[str] = DEFAULT_BRATS_MODALITIES,
    label_dir: Path | str | None = None,
    allow_label_fallback_from_image: bool = False,
) -> list[MedicalVolumeRecord]:
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Missing BraTS24 data root: {root}")
    explicit_label_dir = Path(label_dir) if label_dir is not None else None
    records: list[MedicalVolumeRecord] = []
    missing_labels: list[str] = []
    for cohort in cohorts:
        cohort_dir = root / cohort
        if not cohort_dir.exists():
            raise FileNotFoundError(f"Missing BraTS24 cohort directory: {cohort_dir}")
        for modality in modalities:
            modality_dir = cohort_dir / f"Images-{modality}"
            if not modality_dir.exists():
                raise FileNotFoundError(
                    f"Missing BraTS24 modality directory: {modality_dir}"
                )
            for image_path in sorted(modality_dir.glob("*.nii.gz")):
                case_id = _sample_id_from_image(image_path, modality)
                label_path = discover_brats_label_path(
                    root, cohort, case_id, explicit_label_dir
                )
                if label_path is None and allow_label_fallback_from_image:
                    label_path = image_path
                if label_path is None:
                    missing_labels.append(f"{cohort}/{case_id}")
                    continue
                records.append(
                    MedicalVolumeRecord(
                        image=str(image_path),
                        label=str(label_path),
                        image_path=str(image_path),
                        label_path=str(label_path),
                        modality=modality,
                        case_id=case_id,
                        dataset="BraTS24",
                        cohort=cohort,
                    )
                )
    if missing_labels and (not allow_label_fallback_from_image):
        preview = ", ".join(missing_labels[:10])
        suffix = " ..." if len(missing_labels) > 10 else ""
        raise FileNotFoundError(
            f"Could not find BraTS segmentation labels for {len(missing_labels)} volumes. Examples: {preview}{suffix}. Set data.label_dir if labels are stored outside the cohort folders."
        )
    return sorted(records, key=lambda item: (item.cohort, item.case_id, item.modality))


def split_records_by_case(
    records: Sequence[MedicalVolumeRecord], val_fraction: float, seed: int
) -> tuple[list[MedicalVolumeRecord], list[MedicalVolumeRecord]]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1).")
    grouped: dict[tuple[str, str], list[MedicalVolumeRecord]] = {}
    for record in records:
        grouped.setdefault((record.cohort, record.case_id), []).append(record)
    keys = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)
    val_count = max(1, math.ceil(len(keys) * val_fraction))
    val_keys = set(keys[:val_count])
    train: list[MedicalVolumeRecord] = []
    val: list[MedicalVolumeRecord] = []
    for key in sorted(keys):
        target = val if key in val_keys else train
        target.extend(grouped[key])
    return (train, val)


def maybe_prepare_brats_datalists(
    cfg: dict[str, Any], rebuild: bool = False
) -> tuple[Path, Path]:
    config_path = cfg.get("_config_path")
    data_cfg = cfg["data"]
    train_path = resolve_path(data_cfg["train_datalist"], config_path)
    val_path = resolve_path(data_cfg["val_datalist"], config_path)
    assert train_path is not None and val_path is not None
    if train_path.exists() and val_path.exists() and (not rebuild):
        return (train_path, val_path)
    data_root = resolve_path(data_cfg["data_root"], config_path)
    label_dir = resolve_path(data_cfg.get("label_dir"), config_path)
    if data_root is None:
        raise ValueError("data.data_root is required.")
    records = discover_brats24_records(
        data_root=data_root,
        cohorts=tuple(data_cfg.get("cohorts", DEFAULT_BRATS_COHORTS)),
        modalities=tuple(data_cfg.get("modalities", DEFAULT_BRATS_MODALITIES)),
        label_dir=label_dir,
        allow_label_fallback_from_image=bool(
            data_cfg.get("allow_label_fallback_from_image", False)
        ),
    )
    train, val = split_records_by_case(
        records,
        val_fraction=float(data_cfg.get("val_fraction", 0.2)),
        seed=int(cfg.get("experiment", {}).get("seed", 42)),
    )
    write_datalist(train, train_path)
    write_datalist(val, val_path)
    return (train_path, val_path)


def load_configured_datalists(
    cfg: dict[str, Any], rebuild: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_path, val_path = maybe_prepare_brats_datalists(cfg, rebuild=rebuild)
    return (read_datalist(train_path), read_datalist(val_path))
