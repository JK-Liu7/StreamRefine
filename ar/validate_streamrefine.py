"""Check release syntax, configuration, imports, and optional file checksums."""

from __future__ import annotations
import argparse
import ast
import hashlib
from importlib.util import resolve_name
from pathlib import Path
import train_streamrefine
import train_teacher
from streamrefine.config import DATASET_PAIRS, TASKS, VARIANT_MODES, resolve_config

ROOT = Path(__file__).resolve().parent.parent


def validate_release(check_manifest: bool = False) -> dict[str, int]:
    files = [p for tree in ("ar", "vidtok_rec") for p in sorted((ROOT / tree).rglob("*.py"))]
    for path in files:
        tree = ast.parse(
            path.read_text(encoding="utf-8"), filename=path.relative_to(ROOT).as_posix()
        )
        compile(tree, path.name, "exec")
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                package = ".".join(path.relative_to(ROOT).parent.parts[1:])
                modules = [
                    resolve_name("." * node.level + name, package)
                    for name in ([node.module] if node.module else [n.name for n in node.names])
                ]
            else:
                modules = [node.module or ""]
            for module in modules:
                if not module.startswith(("streamrefine.", "streamrefine_tokenizer.", "tools.")):
                    continue
                folder = "vidtok_rec" if module.startswith("streamrefine_tokenizer.") else "ar"
                candidate = ROOT / folder / Path(*module.split("."))
                if not candidate.with_suffix(".py").is_file() and (
                    not (candidate / "__init__.py").is_file()
                ):
                    raise ValueError(f"Missing dependency {module} in {path.name}")
    presets = ROOT / "ar/configs/streamrefine/methods"
    if set(VARIANT_MODES) != {"fixed_k", "streamrefine"} or {
        p.name for p in presets.iterdir() if p.suffix in {".yaml", ".yml", ".json"}
    } != {f"{name}.yaml" for name in VARIANT_MODES}:
        raise ValueError("Expected exactly the Fixed-K Refine and StreamRefine presets")
    for dataset, base in (
        ("brats24", "base"),
        ("synthrad", "base_synthrad"),
        ("autopet", "base_autopet"),
    ):
        config = resolve_config(
            base_path=ROOT / f"ar/configs/streamrefine/{base}.yaml",
            dataset_path=ROOT / f"ar/configs/streamrefine/datasets/{dataset}.yaml",
            variant="streamrefine",
        )
        if (
            config["benefit"]["translation_metric"] != "latent_mae"
            or config["benefit"]["anatomy_metric"] != "pir"
        ):
            raise ValueError(f"Unexpected objective for {dataset}")
        if tuple(config["data"]["supported_pairs"]) != DATASET_PAIRS[dataset]:
            raise ValueError(f"Incorrect translation tasks in {dataset} YAML")
    # Resolve both CLIs without opening datasets, tokenizer weights or checkpoints.
    teacher_parser = train_teacher.build_parser()
    train_parser = train_streamrefine.build_parser()
    outputs = set()
    for task, dataset in TASKS.items():
        args = teacher_parser.parse_args(["--task", task, "--print-config"])
        teacher = train_teacher.resolve_task_config(args, task)
        outputs.add(teacher["project"]["output_dir"])
        if dataset == "synthrad" and (teacher["model"]["depth"], teacher["model"]["hidden_size"]) != (8, 384):
            raise ValueError(f"Expected an 8-layer, width-384 SynthRAD model for {task}")
        for variant, method in VARIANT_MODES.items():
            argv = ["--task", task, "--variant", variant, "--teacher-checkpoint", "teacher_best.pt", "--print-config"]
            dmd = train_streamrefine.resolve_args_config(train_parser.parse_args(argv))
            if ("dmd" not in dmd or dmd["method"]["mode"] != method or dmd["data"]["dataset"] != dataset
                    or dmd["benefit"]["auto_calibration"]["enabled"] != (variant == "streamrefine")
                    or dmd["data"]["pair"] != task or dmd["model"] != teacher["model"]
                    or dmd["latent"] != teacher["latent"] or dmd["data"] != teacher["data"]):
                raise ValueError(f"Teacher and DMD presets disagree for {task}/{method}")
    if len(outputs) != len(TASKS):
        raise ValueError("Teacher tasks must use separate output directories")
    checked = 0
    if check_manifest:
        for line in (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT.resolve()):
                raise ValueError("Manifest path escapes release")
            # Match .gitattributes. Git normalizes text to LF, while PNG bytes stay intact.
            payload = path.read_bytes()
            if path.suffix.lower() != ".png":
                payload = payload.replace(b"\r\n", b"\n")
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            checked += 1
    return {
        "python_files": len(files), "dataset_configs": len(DATASET_PAIRS),
        "teacher_tasks": len(outputs), "dmd_presets": len(VARIANT_MODES) * len(TASKS), "checksums": checked,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    print(validate_release(args.manifest))
