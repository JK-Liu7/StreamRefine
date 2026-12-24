from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn

if __package__:
    from .config import add_project_to_path, add_vidtok_to_path, resolve_path
else:
    from config import add_project_to_path, add_vidtok_to_path, resolve_path


class MedicalVidTokWrapper(nn.Module):
    """Adapt grayscale medical volumes to VidTok's RGB video interface."""

    def __init__(self, vidtok_model: nn.Module) -> None:
        super().__init__()
        self.model = vidtok_model

    def forward(
        self, x_gray: torch.Tensor, n_steps: int | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if x_gray.ndim != 5 or x_gray.shape[1] != 1:
            raise ValueError(
                f"Expected [B,1,T,H,W] grayscale tensor, got {tuple(x_gray.shape)}"
            )
        x_rgb = x_gray.repeat(1, 3, 1, 1, 1)
        if n_steps is None:
            out = self.model(x_rgb)
            z, x_rec_rgb, reg_log = parse_vidtok_output(out)
        else:
            z = self.model.encoder(x_rgb)
            z, reg_log = self.model.regularization(z, n_steps=n_steps)
            x_rec_rgb = self.model.decode(z)
        x_rec_gray = x_rec_rgb.mean(dim=1, keepdim=True)
        return (
            x_rec_gray,
            {
                "z": z,
                "x_rgb": x_rgb,
                "x_rec_rgb": x_rec_rgb,
                "reg_log": reg_log,
                "indices": reg_log.get("indices"),
            },
        )


def parse_vidtok_output(
    out: Any,
) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, Any]]:
    if isinstance(out, tuple):
        if len(out) == 3:
            z, x_rec, reg_log = out
            return (z, x_rec, reg_log if isinstance(reg_log, dict) else {})
        if len(out) == 2:
            x_rec, reg_log = out
            return (None, x_rec, reg_log if isinstance(reg_log, dict) else {})
    if isinstance(out, dict):
        x_rec = out.get("x_rec")
        if x_rec is None:
            x_rec = out.get("reconstruction")
        if x_rec is None:
            x_rec = out.get("recon")
        if x_rec is None:
            raise ValueError(
                "VidTok output dict did not contain a reconstruction tensor."
            )
        return (out.get("z"), x_rec, out.get("reg_log", out))
    if torch.is_tensor(out):
        return (None, out, {})
    raise TypeError(f"Unsupported VidTok output type: {type(out)!r}")


def load_vidtok_model_from_config(
    vidtok_root: Path | str | None,
    config_path: Path | str,
    ckpt_path: Path | str,
    lightweight_loss: bool = False,
    verbose: bool = False,
) -> nn.Module:
    add_project_to_path()
    add_vidtok_to_path(vidtok_root)
    from omegaconf import OmegaConf
    from vidtok.modules.util import instantiate_from_config

    model_config_path = Path(config_path).expanduser().resolve()
    checkpoint_path = Path(ckpt_path).expanduser().resolve()
    if not model_config_path.is_file():
        raise FileNotFoundError(
            f"VidTok model config does not exist: {model_config_path}"
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"VidTok checkpoint does not exist: {checkpoint_path}")
    model_cfg = OmegaConf.load(str(model_config_path))
    if "model" not in model_cfg:
        top_level_keys = list(model_cfg.keys()) if hasattr(model_cfg, "keys") else []
        raise ValueError(
            f"VidTok model config must contain a top-level 'model' section. Loaded: {model_config_path}; top-level keys: {top_level_keys}. Set vidtok.config_path to vidtok/configs/vidtok_kl_noncausal_488_16chn.yaml, not to a dataset evaluation YAML."
        )
    if "params" not in model_cfg["model"]:
        raise ValueError(
            f"VidTok model config is missing model.params: {model_config_path}"
        )
    model_cfg.model.params.ckpt_path = str(checkpoint_path)
    model_cfg.model.params.ignore_keys = []
    model_cfg.model.params.verbose = verbose
    if lightweight_loss:
        model_cfg.model.params.loss_config = OmegaConf.create(
            {"target": "vidtok_dummy.DummyLoss", "params": {}}
        )
    print(f"[VidTok] model config: {model_config_path}")
    print(f"[VidTok] checkpoint: {checkpoint_path}")
    return instantiate_from_config(model_cfg.model)


def load_medical_wrapper(
    cfg: dict[str, Any],
    ckpt_override: Path | str | None = None,
    lightweight_loss: bool = False,
) -> MedicalVidTokWrapper:
    config_path = cfg.get("_config_path")
    vidtok_cfg = cfg["vidtok"]
    vidtok_root = resolve_path(vidtok_cfg.get("repo_root"), config_path)
    vidtok_config = resolve_path(vidtok_cfg["config_path"], config_path)
    ckpt_path = resolve_path(ckpt_override or vidtok_cfg["ckpt_path"], config_path)
    if (
        vidtok_root is not None
        and vidtok_config is not None
        and (not vidtok_config.exists())
    ):
        candidate = vidtok_root / str(vidtok_cfg["config_path"])
        if candidate.exists():
            vidtok_config = candidate
    if vidtok_config is None or ckpt_path is None:
        raise ValueError("vidtok.config_path and vidtok.ckpt_path are required.")
    if (
        config_path is not None
        and vidtok_config.resolve() == Path(config_path).expanduser().resolve()
    ):
        raise ValueError(
            f"vidtok.config_path points to the outer dataset evaluation config itself: {vidtok_config}. It must point to the VidTok model config under vidtok/configs/."
        )
    model = load_vidtok_model_from_config(
        vidtok_root=vidtok_root,
        config_path=vidtok_config,
        ckpt_path=ckpt_path,
        lightweight_loss=lightweight_loss,
        verbose=bool(vidtok_cfg.get("verbose_load", False)),
    )
    return MedicalVidTokWrapper(model)
