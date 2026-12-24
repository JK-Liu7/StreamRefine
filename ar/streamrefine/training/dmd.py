"""Distribution matching for source-conditioned 3D refinement.

Adapts Self-Forcing model/dmd.py to increasing rectified-flow time, soft
validity masks and one whole latent volume per refinement. Both score models
use a single bidirectionally attended state, never the AR history.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import Tensor, nn

from streamrefine.generation.flow_scheduler import (
    RectifiedFlowScheduler, RectifiedFlowTrainingPair,
)
from .checkpoint import CheckpointCompatibilityError
from .losses import per_case_masked


def initialize_from_teacher(
    model: nn.Module, config: Mapping[str, Any], *, provenance: Mapping[str, Any] | None = None,
) -> None:
    """Load every velocity parameter, leaving the AR-only benefit head fresh."""
    path = Path(config["dmd"]["teacher_checkpoint"]).expanduser()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("The teacher must be a state dict or a mapping with model/state_dict")
    for key in ("dataset", "pair"):
        if key in checkpoint and checkpoint[key] != config["data"][key]:
            raise ValueError(f"DMD teacher {key} differs from the training task")
    if (checkpoint.get("prediction", "velocity") != "velocity"
            or checkpoint.get("time_direction", "noise_to_data") != "noise_to_data"):
        raise ValueError("The DMD teacher must predict increasing-time rectified-flow velocity")
    geometry = checkpoint.get("model_geometry", {})
    for key in ("in_channels", "out_channels", "patch_size_dhw", "depth", "hidden_size",
                "num_heads", "mlp_ratio", "rope_base"):
        if key in geometry and geometry[key] != config["model"][key]:
            raise ValueError(f"DMD teacher geometry differs for {key}")
    if provenance is not None:
        identity = checkpoint.get("provenance", {})
        for key in ("latent_statistics_sha256", "generation_contract_sha256",
                    "tokenizer_checkpoint_sha256", "tokenizer_config_sha256", "cache_schema"):
            if key in identity and identity[key] != provenance[key]:
                raise ValueError(f"DMD teacher latent contract differs for {key}")
    if "policy_state" in checkpoint or "dmd" in checkpoint:
        raise ValueError("Expected a pretrained non-AR teacher, got a StreamRefine training checkpoint")
    weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(weights, Mapping) or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in weights.items()
    ):
        raise ValueError("Invalid DMD teacher state dict")
    weights = {k.removeprefix("module."): v for k, v in weights.items()}
    # A non-AR export can omit k entirely. If a constant slot was used,
    # broadcast row zero so each k initially represents the same velocity.
    key = "refinement_embedding.weight"
    expected = model.state_dict()
    embedding = weights.pop(key, None)
    if embedding is None:
        weights[key] = torch.zeros_like(expected[key], device="cpu")
    else:
        if embedding.ndim != 2 or not len(embedding) or embedding.shape[1] != expected[key].shape[1]:
            raise ValueError("Incompatible teacher refinement_embedding.weight")
        weights[key] = embedding[:1].expand_as(expected[key])
    for name, value in expected.items():
        if name.startswith("benefit_head."):
            weights[name] = value
    model.load_state_dict(weights, strict=True)


def dmd_surrogate(
    generated: Tensor, teacher_clean: Tensor, fake_clean: Tensor,
    valid: Tensor, *, floor: float,
) -> Tensor:
    """Per-case Self-Forcing surrogate. Only z_k receives the prescribed gradient."""
    with torch.no_grad():
        residual = generated.detach().float() - teacher_clean.float()
        scale = per_case_masked(residual.abs(), valid).clamp_min(floor)
        direction = (fake_clean.float() - teacher_clean.float()) / scale[:, None, None, None, None]
        target = generated.detach().float() - direction
    return 0.5 * per_case_masked((generated.float() - target).square(), valid)


class DMDPostTraining:
    """Frozen teacher, shared k-conditional fake score and its independent optimizer."""

    def __init__(
        self, initialized_model: nn.Module, config: Mapping[str, Any],
        lr_factor: Callable[[int], float],
    ) -> None:
        self.options = config["dmd"]
        self.warmup = int(config["method"]["policy_warmup_steps"])
        self.teacher = copy.deepcopy(initialized_model).eval().requires_grad_(False)
        self.fake_score = copy.deepcopy(initialized_model).train()
        self.fake_score.benefit_head.requires_grad_(False)
        self.flow = RectifiedFlowScheduler()
        self.optimizer = torch.optim.AdamW(
            (p for p in self.fake_score.parameters() if p.requires_grad),
            lr=float(self.options["fake_learning_rate"]),
            weight_decay=float(config["train"]["weight_decay"]), betas=(0.9, 0.95),
        )
        # Follow the refiner's global cosine schedule starting at post-training.
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: lr_factor(step + self.warmup)
        )
        self.updates = 0

    def corrupt(
        self, generated: Tensor, *, noise: Tensor | None = None, time: Tensor | None = None,
    ) -> RectifiedFlowTrainingPair:
        if time is None:
            time = torch.empty(len(generated), device=generated.device).uniform_(
                self.options["time_min"], self.options["time_max"]
            )
        # Even for k>1 the score path starts from independent Gaussian noise.
        return self.flow.make_training_pair(
            generated.detach().float(), noise=noise, flow_time=time,
        )

    def generator_loss(
        self, generated: Tensor, pair: RectifiedFlowTrainingPair, source: Tensor,
        valid: Tensor, coordinates: Tensor, k: int,
    ) -> Tensor:
        """Score exactly the same corrupted z_k with and without k conditioning."""
        with torch.no_grad():
            inputs = dict(
                noisy_state=pair.noisy_state, source_state=source,
                flow_time=pair.flow_time, valid_mask=valid, global_coordinates=coordinates,
            )
            real_v = self.teacher(**inputs, refinement_step=0).velocity
            fake_v = self.fake_score(**inputs, refinement_step=k).velocity
            teacher_clean = self.flow.endpoint_from_velocity(
                pair.noisy_state, real_v.float(), pair.flow_time
            )
            fake_clean = self.flow.endpoint_from_velocity(
                pair.noisy_state, fake_v.float(), pair.flow_time
            )
        return dmd_surrogate(
            generated, teacher_clean, fake_clean, valid, floor=self.options["normalizer_floor"],
        )

    def fake_loss(
        self, generated: Tensor, source: Tensor, valid: Tensor, coordinates: Tensor, k: int,
    ) -> Tensor:
        """Independent velocity regression on detached self-generated volumes."""
        pair = self.corrupt(generated)
        prediction = self.fake_score(
            noisy_state=pair.noisy_state, source_state=source.detach(),
            flow_time=pair.flow_time, refinement_step=k, valid_mask=valid,
            global_coordinates=coordinates,
        ).velocity
        return per_case_masked((prediction.float() - pair.velocity_target).square(), valid)

    def step(self) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.updates += 1

    def state_dict(self) -> dict[str, Any]:
        # The frozen teacher is reloaded from the SHA-256-bound input on resume.
        return {
            "fake_score": self.fake_score.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state: Mapping[str, Any], global_step: int) -> None:
        if not isinstance(state, Mapping) or state.get("updates") != max(0, global_step - self.warmup):
            raise CheckpointCompatibilityError("Missing or inconsistent DMD update count")
        self.fake_score.load_state_dict(state["fake_score"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.updates = int(state["updates"])
