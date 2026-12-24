from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PACKAGE_ROOT.parent
AR_ROOT = WORKSPACE_ROOT / "ar"
if str(AR_ROOT) not in sys.path:
    sys.path.insert(0, str(AR_ROOT))
from streamrefine.paths import resolve_config_path, resolve_runtime_paths


def load_yaml_config(config_path: Path | str) -> dict[str, Any]:
    from omegaconf import OmegaConf

    path = resolve_config_path(config_path).resolve()
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must resolve to a mapping: {path}")
    cfg["_config_path"] = str(path)
    return resolve_runtime_paths(cfg)


def save_yaml_config(cfg: dict[str, Any], output_path: Path | str) -> None:
    from omegaconf import OmegaConf

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=OmegaConf.create(cfg), f=str(path), resolve=True)


def _expand_env(path: str) -> str:
    return os.path.expandvars(os.path.expanduser(path))


def resolve_path(
    path: Path | str | None, config_path: Path | str | None = None
) -> Path | None:
    if path is None:
        return None
    raw = Path(_expand_env(str(path)))
    if raw.is_absolute():
        return raw
    bases: list[Path] = []
    if config_path is not None:
        bases.append(Path(config_path).expanduser().resolve().parent)
    bases.extend([PACKAGE_ROOT, WORKSPACE_ROOT, Path.cwd()])
    for base in bases:
        candidate = (base / raw).resolve()
        if candidate.exists():
            return candidate
    return (bases[0] / raw).resolve() if bases else raw.resolve()


def add_project_to_path() -> None:
    for candidate in (PACKAGE_ROOT, WORKSPACE_ROOT):
        text = str(candidate)
        if text not in sys.path:
            sys.path.insert(0, text)


def add_vidtok_to_path(vidtok_root: Path | str | None) -> Path:
    add_project_to_path()
    candidates: list[Path] = []
    if vidtok_root is not None:
        candidates.append(Path(vidtok_root).expanduser())
    candidates.extend(
        [
            PACKAGE_ROOT / "vidtok",
            WORKSPACE_ROOT / "vidtok",
            WORKSPACE_ROOT / "VidTok",
            WORKSPACE_ROOT / "external" / "VidTok",
        ]
    )
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "vidtok" / "modules").is_dir():
            text = str(candidate)
            if text not in sys.path:
                sys.path.insert(0, text)
            return candidate
        if (candidate / "vidtok" / "vidtok" / "modules").is_dir():
            repo_root = candidate / "vidtok"
            text = str(repo_root)
            if text not in sys.path:
                sys.path.insert(0, text)
            return repo_root
    raise RuntimeError(
        "Could not locate the VidTok Python package. Set vidtok.repo_root to the folder that contains vidtok/modules, or pass --vidtok-root."
    )
