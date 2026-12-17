from __future__ import annotations
import importlib
from pathlib import Path

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
DEFAULT_DATASET_CONFIGS = {
    "brats24": CONFIG_ROOT / "vidtok_kl488_brats24_evaluate.yaml",
    "synthrad": CONFIG_ROOT / "vidtok_kl488_synthrad_evaluate.yaml",
    "autopet": CONFIG_ROOT / "vidtok_kl488_autopet_evaluate.yaml",
}
DATASET_MODULES = {
    "brats24": "datasets",
    "synthrad": "synthrad_datasets",
    "autopet": "autopet_datasets",
}


def normalize_dataset_name(name: str | None) -> str:
    if not name:
        return "brats24"
    normalized = name.lower().replace("-", "").replace("_", "")
    if normalized in {"brats", "brats24"}:
        return "brats24"
    if normalized in {"synthrad", "synthrad2025"}:
        return "synthrad"
    if normalized in {"autopet", "autopetiii"}:
        return "autopet"
    raise ValueError(f"Unsupported dataset: {name}")


def load_dataset_module(dataset_name: str):
    key = normalize_dataset_name(dataset_name)
    if __package__:
        return importlib.import_module(f".{DATASET_MODULES[key]}", package=__package__)
    return importlib.import_module(DATASET_MODULES[key])
