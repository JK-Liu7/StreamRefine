"""Deterministic adapter for the local medical VidTok KL-16ch model."""

from __future__ import annotations
import contextlib
import importlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from torch import Tensor
from .grid_patch_with_coords import COMPRESSION_HWD, PATCH_SIZE_HWD

PrecisionLike = str | torch.dtype


def _canonical_precision(value: PrecisionLike | None) -> str:
    if value is None:
        return "bf16"
    if isinstance(value, torch.dtype):
        mapping = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
        try:
            return mapping[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported autocast dtype: {value}") from exc
    key = str(value).strip().lower().replace("torch.", "")
    aliases = {
        "fp32": "fp32",
        "float32": "fp32",
        "32": "fp32",
        "fp16": "fp16",
        "float16": "fp16",
        "16": "fp16",
        "half": "fp16",
        "bf16": "bf16",
        "bfloat16": "bf16",
    }
    try:
        return aliases[key]
    except KeyError as exc:
        raise ValueError(
            f"precision must be fp32, fp16, or bf16; got {value!r}"
        ) from exc


def _precision_dtype(precision: str) -> torch.dtype | None:
    return {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def _autocast_context(x: Tensor, precision: str):
    dtype = _precision_dtype(precision)
    enabled = dtype is not None and x.device.type == "cuda"
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _unwrap_local_model(model: nn.Module) -> nn.Module:
    """Accept either raw VidTok or the sibling MedicalVidTokWrapper."""
    if hasattr(model, "encode") and hasattr(model, "regularization"):
        return model
    inner = getattr(model, "model", None)
    if (
        isinstance(inner, nn.Module)
        and hasattr(inner, "encode")
        and hasattr(inner, "regularization")
    ):
        return inner
    raise TypeError(
        "Expected a VidTok model exposing encode(), decode(), and regularization.sample"
    )


class VidTokKLMeanEncoder(nn.Module):
    """Encode decoder-compatible KL posterior means without stochastic sampling.

    The wrapper deliberately calls the complete local ``model.encode()`` path.
    It never caches the raw 32-channel encoder moments and never calls a bare
    posterior ``sample()`` method.
    """

    def __init__(
        self,
        model: nn.Module,
        latent_channels: int = 16,
        *,
        precision: PrecisionLike = "bf16",
    ) -> None:
        super().__init__()
        self.model = _unwrap_local_model(model)
        regularization = getattr(self.model, "regularization", None)
        if regularization is None or not hasattr(regularization, "sample"):
            raise TypeError(
                "The loaded VidTok model must expose a KL regularization.sample flag"
            )
        if getattr(self.model, "is_causal", None) is not False:
            raise ValueError(
                "StreamRefine cache-v2 requires an explicitly non-causal VidTok model (model.is_causal must be False)"
            )
        regularizer_name = type(regularization).__name__.lower()
        if "gaussian" not in regularizer_name and "kl" not in regularizer_name:
            raise TypeError(
                f"StreamRefine cache-v2 requires a KL/diagonal-Gaussian regularizer; loaded {type(regularization).__name__}"
            )
        encoder = getattr(self.model, "encoder", None)
        if encoder is not None:
            encoder_causal = getattr(encoder, "is_causal", False)
            if encoder_causal is not False:
                raise ValueError(
                    "Loaded VidTok encoder is causal; non-causal KL-488 is required"
                )
            time_factor = int(getattr(encoder, "time_downsample_factor", 4))
            spatial_stages = getattr(encoder, "spatial_ds", (0, 1, 2))
            spatial_factor = 2 ** len(spatial_stages)
            if (
                time_factor != COMPRESSION_HWD[2]
                or spatial_factor != COMPRESSION_HWD[0]
            ):
                raise ValueError(
                    f"Loaded VidTok compression does not match cache-v2 [H,W,D]=[8,8,4]: spatial={spatial_factor}, temporal={time_factor}"
                )
        self.latent_channels = int(latent_channels)
        if self.latent_channels != 16:
            raise ValueError(
                f"StreamRefine cache-v2 requires 16 latent channels, got {latent_channels}"
            )
        self.precision = _canonical_precision(precision)
        self.model.eval()
        self.model.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """Keep the frozen tokenizer in eval mode even if a parent module trains."""
        super().train(False)
        self.model.eval()
        return self

    def _resolve_call_precision(
        self, precision: PrecisionLike | None, amp_dtype: torch.dtype | None
    ) -> str:
        if precision is not None and amp_dtype is not None:
            raise ValueError("Pass only one of precision or amp_dtype")
        if amp_dtype is not None:
            return _canonical_precision(amp_dtype)
        if precision is not None:
            return _canonical_precision(precision)
        return self.precision

    @staticmethod
    def _parse_encoded_tensor(encoded: Any) -> Tensor:
        if isinstance(encoded, Tensor):
            return encoded
        if isinstance(encoded, (tuple, list)) and encoded:
            if isinstance(encoded[0], Tensor):
                return encoded[0]
        if isinstance(encoded, Mapping):
            for key in ("latent_mu", "z", "latent"):
                value = encoded.get(key)
                if isinstance(value, Tensor):
                    return value
        raise TypeError(
            "VidTok encode() did not return a tensor or a tuple/dict containing its latent"
        )

    def _encode_decoder_compatible_mean(self, x_rgb_btchw: Tensor) -> Tensor:
        regularization = getattr(self.model, "regularization", None)
        if regularization is None or not hasattr(regularization, "sample"):
            raise TypeError(
                "The loaded VidTok model must expose a KL regularization.sample flag; refusing an unverified bare-encoder fallback"
            )
        old_sample = regularization.sample
        try:
            regularization.sample = False
            try:
                encoded = self.model.encode(x_rgb_btchw, return_reg_log=True)
            except TypeError as exc:
                raise TypeError(
                    "Local VidTok encode() must support return_reg_log=True so the full decoder-compatible path can be audited"
                ) from exc
            return self._parse_encoded_tensor(encoded)
        finally:
            regularization.sample = old_sample

    @torch.inference_mode()
    def encode_mean(
        self,
        crop_b1hwd: Tensor,
        *,
        precision: PrecisionLike | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Encode normalized ``[B,1,H=256,W=256,D=16]`` to FP32 KL mean.

        Returns ``[B,16,D/4,H/8,W/8]`` (for the cache tile,
        ``[B,16,4,32,32]``).
        """
        if not isinstance(crop_b1hwd, Tensor):
            raise TypeError(
                f"crop_b1hwd must be a torch.Tensor, got {type(crop_b1hwd)!r}"
            )
        if crop_b1hwd.ndim != 5 or int(crop_b1hwd.shape[1]) != 1:
            raise ValueError(f"Expected [B,1,H,W,D], got {tuple(crop_b1hwd.shape)}")
        h, w, d = map(int, crop_b1hwd.shape[2:])
        if (h, w, d) != PATCH_SIZE_HWD:
            raise ValueError(
                f"StreamRefine cache tiles must be HWD={PATCH_SIZE_HWD}, got {(h, w, d)}"
            )
        if not crop_b1hwd.is_floating_point():
            raise TypeError(
                f"VidTok input must be floating point, got {crop_b1hwd.dtype}"
            )
        if not torch.isfinite(crop_b1hwd).all():
            raise ValueError("VidTok input contains NaN or Inf")
        x = crop_b1hwd.permute(0, 1, 4, 2, 3).contiguous().repeat(1, 3, 1, 1, 1)
        call_precision = self._resolve_call_precision(precision, amp_dtype)
        model_input = (
            x.float() if call_precision == "fp32" or x.device.type != "cuda" else x
        )
        self.model.eval()
        with _autocast_context(model_input, call_precision):
            latent_mu = self._encode_decoder_compatible_mean(model_input)
        expected = (
            int(x.shape[0]),
            self.latent_channels,
            d // COMPRESSION_HWD[2],
            h // COMPRESSION_HWD[0],
            w // COMPRESSION_HWD[1],
        )
        if latent_mu.ndim == 5 and int(latent_mu.shape[1]) == 2 * self.latent_channels:
            raise RuntimeError(
                "VidTok encode() returned 32-channel raw KL moments. Cache generation requires the decoder-compatible 16-channel posterior mean."
            )
        if tuple(latent_mu.shape) != expected:
            raise RuntimeError(
                f"Expected posterior mean {expected}, got {tuple(latent_mu.shape)}"
            )
        latent_mu = latent_mu.float()
        if not torch.isfinite(latent_mu).all():
            raise RuntimeError("Non-finite VidTok KL posterior mean")
        return latent_mu

    @staticmethod
    def _parse_decoded_tensor(decoded: Any) -> Tensor:
        if isinstance(decoded, Tensor):
            return decoded
        if (
            isinstance(decoded, (tuple, list))
            and decoded
            and isinstance(decoded[0], Tensor)
        ):
            return decoded[0]
        if isinstance(decoded, Mapping):
            for key in ("x_rec", "reconstruction", "recon"):
                value = decoded.get(key)
                if isinstance(value, Tensor):
                    return value
        raise TypeError("VidTok decode() did not return a reconstruction tensor")

    @torch.inference_mode()
    def decode_raw_mean(
        self, latent_mu_bcdhw: Tensor, *, precision: PrecisionLike | None = None
    ) -> Tensor:
        """Decode raw, unstandardized mean latents to RGB ``[B,3,T,H,W]`` FP32."""
        if not isinstance(latent_mu_bcdhw, Tensor):
            raise TypeError("latent_mu_bcdhw must be a torch.Tensor")
        if latent_mu_bcdhw.ndim == 4:
            latent_mu_bcdhw = latent_mu_bcdhw.unsqueeze(0)
        if (
            latent_mu_bcdhw.ndim != 5
            or int(latent_mu_bcdhw.shape[1]) != self.latent_channels
        ):
            raise ValueError(
                f"Expected [B,{self.latent_channels},D,H,W], got {tuple(latent_mu_bcdhw.shape)}"
            )
        if not latent_mu_bcdhw.is_floating_point():
            raise TypeError(
                f"Latent must be floating point, got {latent_mu_bcdhw.dtype}"
            )
        if not torch.isfinite(latent_mu_bcdhw).all():
            raise ValueError("Latent mean contains NaN or Inf")
        if not hasattr(self.model, "decode"):
            raise TypeError("Loaded VidTok model does not expose decode()")
        call_precision = (
            _canonical_precision(precision) if precision is not None else self.precision
        )
        decoder_input = (
            latent_mu_bcdhw.float()
            if call_precision == "fp32" or latent_mu_bcdhw.device.type != "cuda"
            else latent_mu_bcdhw
        )
        self.model.eval()
        with _autocast_context(decoder_input, call_precision):
            decoded = self.model.decode(decoder_input)
        reconstruction = self._parse_decoded_tensor(decoded).float()
        if (
            reconstruction.ndim != 5
            or int(reconstruction.shape[0]) != int(latent_mu_bcdhw.shape[0])
            or int(reconstruction.shape[1]) != 3
        ):
            raise RuntimeError(
                f"Expected decoded RGB [B,3,T,H,W], got {tuple(reconstruction.shape)}"
            )
        if not torch.isfinite(reconstruction).all():
            raise RuntimeError("VidTok reconstruction contains NaN or Inf")
        return reconstruction


def _import_sibling_vidtok_wrapper(vidtok_rec_root: Path | str | None = None):
    if vidtok_rec_root is None:
        project_root = Path(__file__).resolve().parents[3]
        root = project_root / "vidtok_rec"
    else:
        root = Path(vidtok_rec_root).expanduser().resolve()
    wrapper_path = root / "streamrefine_tokenizer" / "vidtok_wrapper.py"
    if not wrapper_path.is_file():
        raise FileNotFoundError(
            f"Could not locate sibling VidTok loader at {wrapper_path}. Pass vidtok_rec_root explicitly."
        )
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    module = importlib.import_module("streamrefine_tokenizer.vidtok_wrapper")
    loaded_path = Path(module.__file__).resolve()
    if loaded_path != wrapper_path.resolve():
        raise ImportError(
            f"streamrefine_tokenizer.vidtok_wrapper resolved to {loaded_path}, expected {wrapper_path}"
        )
    return module


def _resolve_checkpoint_path(
    config_or_path: Mapping[str, Any] | Path | str, checkpoint_path: Path | str | None
) -> Path:
    """Mirror the sibling loader's config-relative checkpoint resolution."""
    raw: Path | str | None = checkpoint_path
    config_file: Path | None = None
    if isinstance(config_or_path, Mapping):
        if raw is None:
            vidtok_cfg = config_or_path.get("vidtok")
            if not isinstance(vidtok_cfg, Mapping):
                raise ValueError("Config mapping must contain a 'vidtok' mapping")
            raw = vidtok_cfg.get("ckpt_path") or vidtok_cfg.get("checkpoint_path")
        config_value = config_or_path.get("_config_path")
        if config_value:
            config_file = Path(str(config_value)).expanduser().resolve()
    if raw is None:
        raise ValueError("A VidTok checkpoint path is required")
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates: list[Path] = []
    if config_file is not None:
        candidates.append((config_file.parent / path).resolve())
    candidates.append(path.resolve())
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _load_checkpoint_state_dict(checkpoint_path: Path) -> Mapping[str, Any]:
    """Load a trusted local VidTok state dict for a strict coverage audit."""
    filename = str(checkpoint_path)
    load_kwargs: dict[str, Any] = {"map_location": "cpu"}

    def load_with_optional_mmap(*, weights_only: bool):
        try:
            return torch.load(
                filename, weights_only=weights_only, mmap=True, **load_kwargs
            )
        except (TypeError, ValueError, RuntimeError) as mmap_error:
            if "mmap" not in str(mmap_error).lower():
                raise
            return torch.load(filename, weights_only=weights_only, **load_kwargs)

    try:
        try:
            payload = load_with_optional_mmap(weights_only=True)
        except TypeError as compatibility_error:
            if "weights_only" not in str(compatibility_error):
                raise
            payload = torch.load(filename, **load_kwargs)
        except Exception:
            payload = load_with_optional_mmap(weights_only=False)
    except Exception as load_error:
        raise RuntimeError(
            f"Could not inspect VidTok checkpoint state_dict: {checkpoint_path}"
        ) from load_error
    state_dict = (
        payload.get("state_dict", payload) if isinstance(payload, Mapping) else None
    )
    if not isinstance(state_dict, Mapping):
        raise TypeError(
            f"VidTok checkpoint must be a state_dict mapping or contain a 'state_dict' mapping: {checkpoint_path}"
        )
    return state_dict


def _audit_checkpoint_model_coverage(
    model: nn.Module, checkpoint_path: Path | str
) -> dict[str, Any]:
    """Fail closed when strict=False left any encoder/decoder weight unloaded.

    The upstream VidTok constructor deliberately loads checkpoints with
    ``strict=False`` to permit training-only loss/discriminator differences.
    StreamRefine may ignore those training-only keys, but every encoder and
    decoder tensor must exist with the exact configured shape.
    """
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"VidTok checkpoint does not exist: {path}")
    checkpoint_state = _load_checkpoint_state_dict(path)
    model_state = model.state_dict()
    core_prefixes = ("encoder.", "decoder.")
    required = {
        key: value
        for key, value in model_state.items()
        if str(key).startswith(core_prefixes)
    }
    if not required:
        raise RuntimeError(
            "Loaded VidTok model exposes no encoder./decoder. state_dict tensors; checkpoint coverage cannot be verified"
        )
    missing = sorted((key for key in required if key not in checkpoint_state))
    shape_mismatches: list[dict[str, Any]] = []
    for key, expected_tensor in required.items():
        if key not in checkpoint_state:
            continue
        actual_tensor = checkpoint_state[key]
        actual_shape = tuple(getattr(actual_tensor, "shape", ()))
        expected_shape = tuple(expected_tensor.shape)
        if actual_shape != expected_shape:
            shape_mismatches.append(
                {
                    "key": key,
                    "checkpoint_shape": list(actual_shape),
                    "model_shape": list(expected_shape),
                }
            )
    unexpected_core = sorted(
        (
            str(key)
            for key in checkpoint_state
            if str(key).startswith(core_prefixes) and key not in model_state
        )
    )
    if missing or shape_mismatches or unexpected_core:
        preview = {
            "missing_core_keys": missing[:20],
            "shape_mismatches": shape_mismatches[:20],
            "unexpected_core_keys": unexpected_core[:20],
        }
        raise RuntimeError(
            f"VidTok checkpoint is not an exact encoder/decoder match. The upstream strict=False load is rejected for cache generation: {preview}"
        )
    return {
        "policy": "exact_encoder_decoder_key_shape_v1",
        "required_core_key_count": len(required),
        "matched_core_key_count": len(required),
        "missing_core_key_count": 0,
        "shape_mismatch_count": 0,
        "unexpected_core_key_count": 0,
    }


def load_vidtok_kl_mean_encoder(
    config_path: Mapping[str, Any] | Path | str,
    checkpoint_path: Path | str | None = None,
    *,
    vidtok_root: Path | str | None = None,
    vidtok_rec_root: Path | str | None = None,
    device: torch.device | str | None = None,
    precision: PrecisionLike = "bf16",
    latent_channels: int = 16,
    lightweight_loss: bool = True,
    verbose: bool = False,
) -> VidTokKLMeanEncoder:
    """Load via the sibling medical VidTok loader; no server path is embedded.

    ``config_path`` accepts either the outer StreamRefine config mapping used
    by the precompute CLI or a direct VidTok model YAML path.
    """
    sibling = _import_sibling_vidtok_wrapper(vidtok_rec_root)
    resolved_checkpoint_path = _resolve_checkpoint_path(config_path, checkpoint_path)
    if isinstance(config_path, Mapping):
        cfg = dict(config_path)
        if "vidtok" not in cfg or not isinstance(cfg["vidtok"], Mapping):
            raise ValueError("Config mapping must contain a 'vidtok' mapping")
        cfg["vidtok"] = dict(cfg["vidtok"])
        if vidtok_root is not None:
            cfg["vidtok"]["repo_root"] = str(vidtok_root)
        cfg["vidtok"]["verbose_load"] = bool(verbose)
        medical_wrapper = sibling.load_medical_wrapper(
            cfg, ckpt_override=checkpoint_path, lightweight_loss=lightweight_loss
        )
        model = medical_wrapper.model
    else:
        if checkpoint_path is None:
            raise ValueError(
                "checkpoint_path is required when passing a direct model config path"
            )
        model = sibling.load_vidtok_model_from_config(
            vidtok_root=vidtok_root,
            config_path=config_path,
            ckpt_path=checkpoint_path,
            lightweight_loss=lightweight_loss,
            verbose=verbose,
        )
    checkpoint_audit = _audit_checkpoint_model_coverage(model, resolved_checkpoint_path)
    if device is not None:
        model = model.to(device)
    wrapper = VidTokKLMeanEncoder(
        model, latent_channels=latent_channels, precision=precision
    )
    wrapper.checkpoint_audit = checkpoint_audit
    return wrapper
