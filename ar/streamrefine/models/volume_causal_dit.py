"""Continuous 3D block-causal DiT editor for StreamRefine."""

from __future__ import annotations
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from .attention import MultiHeadAttention, build_state_block_causal_mask
from .kv_cache import KVCacheEntry, LayerKVCache, TargetHistoryKVCache
from .patchify3d import (
    PatchGrid3D,
    as_3tuple,
    dense_coordinate_grid,
    patchify_3d,
    patchify_dense_coordinates,
    patchify_valid_mask,
    unpatchify_3d,
)


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous scalar time embedding followed by a small learned projection."""

    def __init__(self, hidden_dim: int, frequency_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        frequency_dim = hidden_dim if frequency_dim is None else int(frequency_dim)
        frequency_dim = max(2, frequency_dim)
        self.frequency_dim = frequency_dim
        self.projection = nn.Sequential(
            nn.Linear(frequency_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        if time.ndim != 1:
            raise ValueError(f"flow time must be [B], got {tuple(time.shape)}")
        half = self.frequency_dim // 2
        exponent = (
            -math.log(10000.0)
            * torch.arange(half, device=time.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        frequencies = exponent.exp()
        angles = time.to(dtype=torch.float32)[:, None] * frequencies[None]
        embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
        if embedding.shape[-1] < self.frequency_dim:
            embedding = nn.functional.pad(
                embedding, (0, self.frequency_dim - embedding.shape[-1])
            )
        return self.projection(embedding.to(dtype=self.projection[0].weight.dtype))


class FeedForward(nn.Module):
    def __init__(self, hidden_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        inner_dim = max(hidden_dim, int(round(hidden_dim * float(mlp_ratio))))
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, inner_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.network(hidden)


class VolumeCausalDiTBlock(nn.Module):
    """One target block-causal layer with static source cross-attention."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        mlp_ratio: float,
        dropout: float,
        rope_base: float,
    ) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = MultiHeadAttention(
            hidden_dim, num_heads, dropout=dropout, rope_base=rope_base
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.source_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = MultiHeadAttention(
            hidden_dim, num_heads, dropout=dropout, rope_base=rope_base
        )
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = FeedForward(hidden_dim, mlp_ratio, dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        source_hidden: torch.Tensor,
        *,
        target_coordinates: torch.Tensor,
        source_coordinates: torch.Tensor,
        block_causal_mask: torch.Tensor | None,
        target_valid_mask: torch.Tensor,
        source_valid_mask: torch.Tensor,
        source_kv: KVCacheEntry | None = None,
        target_history_kv: KVCacheEntry | None = None,
        incremental_target: bool = False,
        return_target_kv: bool = False,
    ) -> (
        tuple[torch.Tensor, KVCacheEntry]
        | tuple[torch.Tensor, KVCacheEntry, KVCacheEntry]
    ):
        normalized = self.self_norm(hidden)
        if incremental_target:
            current_target_kv = self.self_attention.project_kv(
                normalized,
                key_coordinates=target_coordinates,
                key_valid_mask=target_valid_mask,
            )
            if target_history_kv is None:
                combined_target_kv = current_target_kv
            else:
                if target_history_kv.key.device != current_target_kv.key.device:
                    raise ValueError(
                        "target-history cache and current query must share a device"
                    )
                history_key = target_history_kv.key.detach().to(
                    dtype=current_target_kv.key.dtype
                )
                history_value = target_history_kv.value.detach().to(
                    dtype=current_target_kv.value.dtype
                )
                if (
                    target_history_kv.valid_mask is None
                    or current_target_kv.valid_mask is None
                ):
                    if not (
                        target_history_kv.valid_mask is None
                        and current_target_kv.valid_mask is None
                    ):
                        raise ValueError(
                            "target-history and current K/V must agree on valid_mask presence"
                        )
                    combined_valid = None
                else:
                    combined_valid = torch.cat(
                        [
                            target_history_kv.valid_mask.detach().to(
                                device=current_target_kv.valid_mask.device,
                                dtype=torch.bool,
                            ),
                            current_target_kv.valid_mask,
                        ],
                        dim=1,
                    )
                combined_target_kv = KVCacheEntry(
                    key=torch.cat([history_key, current_target_kv.key], dim=2),
                    value=torch.cat([history_value, current_target_kv.value], dim=2),
                    valid_mask=combined_valid,
                )
            self_result = self.self_attention(
                normalized,
                query_coordinates=target_coordinates,
                query_valid_mask=target_valid_mask,
                precomputed_kv=combined_target_kv,
            )
        else:
            self_result = self.self_attention(
                normalized,
                query_coordinates=target_coordinates,
                key_coordinates=target_coordinates,
                allowed_mask=block_causal_mask,
                query_valid_mask=target_valid_mask,
                key_valid_mask=target_valid_mask,
            )
            current_tokens = int(source_coordinates.shape[1])
            projected = self_result.projected_kv
            current_target_kv = KVCacheEntry(
                key=projected.key[:, :, -current_tokens:],
                value=projected.value[:, :, -current_tokens:],
                valid_mask=None
                if projected.valid_mask is None
                else projected.valid_mask[:, -current_tokens:],
            )
        hidden = hidden + self_result.hidden
        normalized = self.cross_norm(hidden)
        if source_kv is None:
            cross_result = self.cross_attention(
                normalized,
                context=self.source_norm(source_hidden),
                query_coordinates=target_coordinates,
                key_coordinates=source_coordinates,
                query_valid_mask=target_valid_mask,
                key_valid_mask=source_valid_mask,
            )
        else:
            cross_result = self.cross_attention(
                normalized,
                query_coordinates=target_coordinates,
                query_valid_mask=target_valid_mask,
                precomputed_kv=source_kv,
            )
        hidden = hidden + cross_result.hidden
        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        if return_target_kv:
            return (hidden, cross_result.projected_kv, current_target_kv)
        return (hidden, cross_result.projected_kv)


@dataclass
class VolumeCausalDiTOutput:
    velocity: torch.Tensor
    current_hidden: torch.Tensor
    benefit_score: torch.Tensor
    cache_metadata: dict[str, Any]
    source_cache: LayerKVCache | None = None
    target_history_cache: TargetHistoryKVCache | None = None


class VolumeCausalDiT(nn.Module):
    """A continuous latent editor over complete 3D refinement states.

    History tensors are detached at the module boundary.  Within every layer,
    complete states form causal blocks while tokens in the current state attend
    bidirectionally.  Source conditioning remains a separate cross-attention path.
    ``cache_source=True`` stores detached projected K/V and is consequently meant
    for rollout/inference reuse, not a later gradient-bearing paired path.
    """

    def __init__(
        self,
        in_channels: int = 16,
        *,
        out_channels: int | None = None,
        patch_size_dhw: int | Sequence[int] = (2, 1, 1),
        hidden_size: int = 512,
        hidden_dim: int | None = None,
        depth: int = 12,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        max_refinement_steps: int = 4,
        detach_benefit_input: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = (
            self.in_channels if out_channels is None else int(out_channels)
        )
        self.patch_size_dhw = as_3tuple(patch_size_dhw, "patch_size_dhw")
        if hidden_dim is not None:
            if int(hidden_size) != 512 and int(hidden_size) != int(hidden_dim):
                raise ValueError(
                    f"hidden_size={hidden_size} conflicts with hidden_dim={hidden_dim}"
                )
            hidden_size = int(hidden_dim)
        self.hidden_dim = int(hidden_size)
        self.hidden_size = self.hidden_dim
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.max_refinement_steps = int(max_refinement_steps)
        self.detach_benefit_input = bool(detach_benefit_input)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if self.in_channels <= 0 or self.out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive")
        if self.depth <= 0:
            raise ValueError(f"depth must be positive, got {self.depth}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.hidden_dim <= 0 or self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be positive and divisible by num_heads")
        if float(mlp_ratio) <= 0:
            raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must lie in [0,1), got {dropout}")
        if self.max_refinement_steps <= 0:
            raise ValueError("max_refinement_steps must be positive")
        patch_volume = math.prod(self.patch_size_dhw)
        self.target_projection = nn.Linear(
            self.in_channels * patch_volume, self.hidden_dim
        )
        self.source_projection = nn.Linear(
            self.in_channels * patch_volume, self.hidden_dim
        )
        self.time_embedding = SinusoidalTimeEmbedding(self.hidden_dim)
        self.refinement_embedding = nn.Embedding(
            self.max_refinement_steps + 1, self.hidden_dim
        )
        self.blocks = nn.ModuleList(
            [
                VolumeCausalDiTBlock(
                    self.hidden_dim,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    rope_base=rope_base,
                )
                for _ in range(self.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim)
        self.velocity_projection = nn.Linear(
            self.hidden_dim, self.out_channels * patch_volume
        )
        self.benefit_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, 1)
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def _canonical_batch_vector(
        self,
        value: torch.Tensor | float | int,
        *,
        batch_size: int,
        device: torch.device,
        name: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.ndim == 0:
            tensor = tensor.expand(batch_size)
        if tensor.shape != (batch_size,):
            raise ValueError(f"{name} must be scalar or [B], got {tuple(tensor.shape)}")
        return tensor

    def _canonical_history(
        self,
        history_states: Sequence[torch.Tensor] | torch.Tensor | None,
        *,
        expected_shape: tuple[int, ...],
    ) -> list[torch.Tensor]:
        if history_states is None:
            return []
        if isinstance(history_states, torch.Tensor):
            if history_states.ndim == 5:
                states = [history_states]
            elif history_states.ndim == 6:
                states = [
                    history_states[:, index] for index in range(history_states.shape[1])
                ]
            else:
                raise ValueError(
                    f"history tensor must be [B,C,D,H,W] or [B,S,C,D,H,W], got {tuple(history_states.shape)}"
                )
        else:
            states = list(history_states)
        for index, state in enumerate(states):
            if tuple(state.shape) != expected_shape:
                raise ValueError(
                    f"history state {index} must have shape {expected_shape}, got {tuple(state.shape)}"
                )
        return [state.detach() for state in states]

    def _patch_coordinates(
        self,
        coordinates: torch.Tensor | None,
        *,
        batch_size: int,
        spatial_shape_dhw: tuple[int, int, int],
        num_patches: int,
        device: torch.device,
    ) -> torch.Tensor:
        if coordinates is None:
            coordinates = dense_coordinate_grid(
                spatial_shape_dhw, device=device, dtype=torch.float32
            )
        if coordinates.ndim in (4, 5):
            coordinate_spatial_shape = (
                tuple(coordinates.shape[:3])
                if coordinates.ndim == 4
                else tuple(coordinates.shape[1:4])
            )
            if coordinate_spatial_shape != spatial_shape_dhw:
                raise ValueError(
                    f"dense coordinate field has spatial shape {coordinate_spatial_shape}, expected {spatial_shape_dhw}"
                )
            patch_coordinates = patchify_dense_coordinates(
                coordinates, self.patch_size_dhw
            )
        elif coordinates.ndim in (2, 3):
            patch_coordinates = coordinates
        else:
            raise ValueError(
                "global_coordinates must be dense [D,H,W,3]/[B,D,H,W,3] or patch [N,3]/[B,N,3]"
            )
        if patch_coordinates.ndim == 2:
            if patch_coordinates.shape != (num_patches, 3):
                raise ValueError(
                    f"patch coordinates must be [{num_patches},3], got {tuple(patch_coordinates.shape)}"
                )
            patch_coordinates = patch_coordinates.unsqueeze(0).expand(
                batch_size, -1, -1
            )
        elif patch_coordinates.shape == (1, num_patches, 3) and batch_size != 1:
            patch_coordinates = patch_coordinates.expand(batch_size, -1, -1)
        elif patch_coordinates.shape != (batch_size, num_patches, 3):
            raise ValueError(
                f"patch coordinates must be [{batch_size},{num_patches},3], got {tuple(patch_coordinates.shape)}"
            )
        patch_coordinates = patch_coordinates.to(device=device, dtype=torch.float32)
        if not torch.isfinite(patch_coordinates).all():
            raise ValueError("global_coordinates must contain only finite values")
        return patch_coordinates

    def _token_validity(
        self,
        valid_mask: torch.Tensor | None,
        *,
        batch_size: int,
        spatial_shape_dhw: tuple[int, int, int],
        num_patches: int,
        device: torch.device,
    ) -> torch.Tensor:
        if valid_mask is None:
            valid_mask = torch.ones(
                (batch_size, *spatial_shape_dhw), device=device, dtype=torch.float32
            )
        if valid_mask.ndim == 3:
            mask_spatial_shape = tuple(valid_mask.shape)
        elif valid_mask.ndim == 4:
            mask_spatial_shape = tuple(valid_mask.shape[1:])
        elif valid_mask.ndim == 5 and valid_mask.shape[1] == 1:
            mask_spatial_shape = tuple(valid_mask.shape[2:])
        else:
            mask_spatial_shape = ()
        if mask_spatial_shape != spatial_shape_dhw:
            raise ValueError(
                f"valid mask has spatial shape {mask_spatial_shape}, expected {spatial_shape_dhw}"
            )
        fractions = patchify_valid_mask(valid_mask, self.patch_size_dhw)
        if fractions.ndim == 1:
            fractions = fractions.unsqueeze(0).expand(batch_size, -1)
        if fractions.shape[0] == 1 and batch_size != 1:
            fractions = fractions.expand(batch_size, -1)
        if fractions.shape[0] != batch_size:
            raise ValueError(
                f"valid mask batch {fractions.shape[0]} does not match volume batch {batch_size}"
            )
        if fractions.shape[1] != num_patches:
            raise ValueError(
                f"valid mask produced {fractions.shape[1]} patches, expected {num_patches}"
            )
        fractions = fractions.to(device=device, dtype=torch.float32)
        if (
            not torch.isfinite(fractions).all()
            or (fractions < 0).any()
            or (fractions > 1).any()
        ):
            raise ValueError("valid_mask values must be finite and lie in [0,1]")
        return fractions

    @staticmethod
    def _cache_tensor_identity(value: torch.Tensor | None) -> tuple[Any, ...] | None:
        if value is None:
            return None
        return (
            tuple(value.shape),
            tuple(value.stride()),
            int(value.storage_offset()),
            str(value.device),
            str(value.dtype),
            int(value.data_ptr()),
            int(value._version),
        )

    def _source_cache_identity(
        self,
        source_state: torch.Tensor,
        valid_mask: torch.Tensor | None,
        global_coordinates: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        return (
            "streamrefine_source_cache_identity_v1",
            self._cache_tensor_identity(source_state),
            self._cache_tensor_identity(valid_mask),
            self._cache_tensor_identity(global_coordinates),
        )

    def _target_cache_identity(
        self,
        source_state: torch.Tensor,
        valid_mask: torch.Tensor | None,
        global_coordinates: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        return (
            "streamrefine_target_history_cache_identity_v1",
            self._source_cache_identity(source_state, valid_mask, global_coordinates),
        )

    def predict_benefit_from_hidden(
        self,
        current_hidden: torch.Tensor,
        token_fraction: torch.Tensor,
        *,
        detach_input: bool | None = None,
    ) -> torch.Tensor:
        """Pool valid current tokens and apply the scalar benefit readout.

        Detaching defaults to the model setting.  This keeps stopping supervision
        out of the editor while still leaving the benefit-head parameters trainable.
        """
        if current_hidden.ndim != 3:
            raise ValueError(
                f"current_hidden must be [B,N,H], got {tuple(current_hidden.shape)}"
            )
        if current_hidden.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"current_hidden width must be {self.hidden_dim}, got {current_hidden.shape[-1]}"
            )
        if token_fraction.shape != current_hidden.shape[:2]:
            raise ValueError(
                f"token_fraction must be {tuple(current_hidden.shape[:2])}, got {tuple(token_fraction.shape)}"
            )
        weights = token_fraction.to(
            device=current_hidden.device, dtype=current_hidden.dtype
        )
        if not (weights > 0).any(dim=1).all():
            raise ValueError("each sample must contain at least one valid token")
        pooled = (current_hidden * weights.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / weights.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(weights.dtype).eps
        )
        should_detach = (
            self.detach_benefit_input if detach_input is None else bool(detach_input)
        )
        benefit_input = pooled.detach() if should_detach else pooled
        return self.benefit_head(benefit_input).squeeze(-1)

    def prepare_source_cache(
        self,
        source_state: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        global_coordinates: torch.Tensor | None = None,
    ) -> LayerKVCache:
        """Project static source K/V once for no-grad rollout or inference reuse."""
        if source_state.ndim != 5:
            raise ValueError(
                f"source_state must be [B,C,D,H,W], got {tuple(source_state.shape)}"
            )
        batch, channels, depth, height, width = source_state.shape
        if channels != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} source channels, got {channels}"
            )
        spatial_shape = (depth, height, width)
        geometry = PatchGrid3D(spatial_shape, self.patch_size_dhw)
        coordinates = self._patch_coordinates(
            global_coordinates,
            batch_size=batch,
            spatial_shape_dhw=spatial_shape,
            num_patches=geometry.num_patches,
            device=source_state.device,
        )
        token_fraction = self._token_validity(
            valid_mask,
            batch_size=batch,
            spatial_shape_dhw=spatial_shape,
            num_patches=geometry.num_patches,
            device=source_state.device,
        )
        token_valid = token_fraction > 0
        if not token_valid.any(dim=1).all():
            raise ValueError("each sample must contain at least one valid source patch")
        with torch.no_grad():
            source_hidden = self.source_projection(
                patchify_3d(source_state, self.patch_size_dhw)
            )
            cache = LayerKVCache(
                self.depth,
                identity=self._source_cache_identity(
                    source_state, valid_mask, global_coordinates
                ),
            )
            for layer_index, block in enumerate(self.blocks):
                entry = block.cross_attention.project_kv(
                    block.source_norm(source_hidden),
                    key_coordinates=coordinates,
                    key_valid_mask=token_valid,
                )
                cache.set(layer_index, entry, detach=True)
        return cache

    def prepare_target_history_cache(
        self,
        source_state: torch.Tensor,
        history_states: Sequence[torch.Tensor] | torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        global_coordinates: torch.Tensor | None = None,
        source_cache: LayerKVCache | None = None,
        max_states: int | None = None,
    ) -> TargetHistoryKVCache:
        """Encode committed clean states sequentially into detached per-layer K/V."""
        if source_state.ndim != 5:
            raise ValueError(
                f"source_state must be [B,C,D,H,W], got {tuple(source_state.shape)}"
            )
        histories = self._canonical_history(
            history_states, expected_shape=tuple(source_state.shape)
        )
        cache_max_states = (
            self.max_refinement_steps if max_states is None else int(max_states)
        )
        if not 0 < cache_max_states <= self.max_refinement_steps:
            raise ValueError(
                f"target-history max_states must lie in [1, {self.max_refinement_steps}], got {cache_max_states}"
            )
        if len(histories) > cache_max_states:
            raise ValueError(
                f"history contains {len(histories)} states but cache capacity is {cache_max_states}"
            )
        geometry = PatchGrid3D(source_state.shape[-3:], self.patch_size_dhw)
        cache = TargetHistoryKVCache(
            self.depth,
            tokens_per_state=geometry.num_patches,
            max_states=cache_max_states,
            max_tokens=cache_max_states * geometry.num_patches,
            identity=self._target_cache_identity(
                source_state, valid_mask, global_coordinates
            ),
        )
        if not histories:
            return cache
        active_source_cache = source_cache
        if active_source_cache is None:
            active_source_cache = self.prepare_source_cache(
                source_state,
                valid_mask=valid_mask,
                global_coordinates=global_coordinates,
            )
        with torch.no_grad():
            for index, state in enumerate(histories):
                encoded = self.score_clean_state(
                    clean_state=state,
                    source_state=source_state,
                    refinement_step=index + 1,
                    history_states=None,
                    valid_mask=valid_mask,
                    global_coordinates=global_coordinates,
                    source_cache=active_source_cache,
                    cache_source=False,
                    target_history_cache=cache,
                    cache_target=True,
                )
                if encoded.target_history_cache is not cache:
                    raise RuntimeError(
                        "target-history cache commit returned a new cache object"
                    )
        return cache

    def forward(
        self,
        noisy_state: torch.Tensor,
        source_state: torch.Tensor,
        flow_time: torch.Tensor | float,
        refinement_step: torch.Tensor | int,
        *,
        history_states: Sequence[torch.Tensor] | torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        global_coordinates: torch.Tensor | None = None,
        source_cache: LayerKVCache | None = None,
        cache_source: bool = False,
        target_history_cache: TargetHistoryKVCache | None = None,
        cache_target: bool = False,
        detach_benefit_input: bool | None = None,
    ) -> VolumeCausalDiTOutput:
        if noisy_state.ndim != 5:
            raise ValueError(
                f"noisy_state must be [B,C,D,H,W], got {tuple(noisy_state.shape)}"
            )
        if tuple(source_state.shape) != tuple(noisy_state.shape):
            raise ValueError(
                f"source_state must match noisy_state, got {tuple(source_state.shape)} and {tuple(noisy_state.shape)}"
            )
        batch, channels, depth, height, width = noisy_state.shape
        if channels != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {channels}")
        spatial_shape = (depth, height, width)
        geometry = PatchGrid3D(spatial_shape, self.patch_size_dhw)
        histories = self._canonical_history(
            history_states, expected_shape=tuple(noisy_state.shape)
        )
        incremental_target = target_history_cache is not None or bool(cache_target)
        active_target_cache = target_history_cache
        if cache_target and active_target_cache is None:
            if histories:
                raise ValueError(
                    "cache_target=True with dense history_states requires a prepared target_history_cache; call prepare_target_history_cache first"
                )
            active_target_cache = TargetHistoryKVCache(
                self.depth,
                tokens_per_state=geometry.num_patches,
                max_states=self.max_refinement_steps,
                max_tokens=self.max_refinement_steps * geometry.num_patches,
                identity=self._target_cache_identity(
                    source_state, valid_mask, global_coordinates
                ),
            )
        if active_target_cache is not None:
            if len(active_target_cache) != self.depth:
                raise ValueError(
                    f"target_history_cache has {len(active_target_cache)} layers, model expects {self.depth}"
                )
            if active_target_cache.identity != self._target_cache_identity(
                source_state, valid_mask, global_coordinates
            ):
                raise ValueError(
                    "target_history_cache was prepared from a different source/coordinate/mask tensor"
                )
            if active_target_cache.tokens_per_state != geometry.num_patches:
                raise ValueError(
                    f"target_history_cache geometry does not match this volume: {active_target_cache.tokens_per_state} versus {geometry.num_patches} tokens per state"
                )
            cached_history_states = active_target_cache.num_states
            if cached_history_states is None:
                raise ValueError(
                    "target_history_cache must declare tensor-derived tokens_per_state"
                )
            if histories and len(histories) != cached_history_states:
                raise ValueError(
                    f"history_states contains {len(histories)} states but the target cache contains {cached_history_states} committed states"
                )
            num_history_states = cached_history_states
        else:
            num_history_states = len(histories)
        num_states = num_history_states + 1
        flow_time = self._canonical_batch_vector(
            flow_time,
            batch_size=batch,
            device=noisy_state.device,
            name="flow_time",
            dtype=torch.float32,
        )
        refinement_step = self._canonical_batch_vector(
            refinement_step,
            batch_size=batch,
            device=noisy_state.device,
            name="refinement_step",
            dtype=torch.long,
        )
        if (refinement_step < 0).any() or (
            refinement_step > self.max_refinement_steps
        ).any():
            raise ValueError(
                f"refinement_step must lie in [0,{self.max_refinement_steps}]"
            )
        if incremental_target and (not bool((refinement_step == num_states).all())):
            raise ValueError(
                f"incremental target cache requires refinement_step to equal the next committed state index ({num_states})"
            )
        if (
            not incremental_target
            and histories
            and (refinement_step < len(histories)).any()
        ):
            raise ValueError(
                "refinement_step must be at least the number of committed history states"
            )
        if (
            not torch.isfinite(flow_time).all()
            or (flow_time < 0).any()
            or (flow_time > 1).any()
        ):
            raise ValueError("flow_time must contain finite values in [0,1]")
        coordinates = self._patch_coordinates(
            global_coordinates,
            batch_size=batch,
            spatial_shape_dhw=spatial_shape,
            num_patches=geometry.num_patches,
            device=noisy_state.device,
        )
        token_fraction = self._token_validity(
            valid_mask,
            batch_size=batch,
            spatial_shape_dhw=spatial_shape,
            num_patches=geometry.num_patches,
            device=noisy_state.device,
        )
        token_valid = token_fraction > 0
        if not token_valid.any(dim=1).all():
            raise ValueError("each sample must contain at least one valid patch")
        current_tokens = self.target_projection(
            patchify_3d(noisy_state, self.patch_size_dhw)
        )
        current_tokens = current_tokens + self.time_embedding(flow_time)[:, None, :]
        current_tokens = (
            current_tokens + self.refinement_embedding(refinement_step)[:, None, :]
        )
        state_tokens: list[torch.Tensor] = []
        if histories and (not incremental_target):
            offsets = torch.arange(
                len(histories), 0, -1, device=noisy_state.device, dtype=torch.long
            )
            history_steps = refinement_step[:, None] - offsets[None, :]
            clean_time = self.time_embedding(
                torch.ones(batch, device=noisy_state.device, dtype=torch.float32)
            )[:, None, :]
            for index, state in enumerate(histories):
                tokens = self.target_projection(patchify_3d(state, self.patch_size_dhw))
                tokens = tokens + clean_time
                tokens = (
                    tokens
                    + self.refinement_embedding(history_steps[:, index])[:, None, :]
                )
                state_tokens.append(tokens)
        state_tokens.append(current_tokens)
        hidden = torch.cat(state_tokens, dim=1)
        source_hidden = self.source_projection(
            patchify_3d(source_state, self.patch_size_dhw)
        )
        if incremental_target:
            target_coordinates = coordinates
            target_valid = token_valid
            block_mask = None
        else:
            target_coordinates = coordinates.repeat(1, num_states, 1)
            target_valid = token_valid.repeat(1, num_states)
            block_mask = build_state_block_causal_mask(
                num_states, geometry.num_patches, device=noisy_state.device
            )
        if source_cache is not None and len(source_cache) != self.depth:
            raise ValueError(
                f"source_cache has {len(source_cache)} layers, model expects {self.depth}"
            )
        if (
            source_cache is not None
            and source_cache.identity
            != self._source_cache_identity(source_state, valid_mask, global_coordinates)
        ):
            raise ValueError(
                "source_cache was prepared from a different source/coordinate/mask tensor"
            )
        if source_cache is not None:
            for layer_index in range(self.depth):
                entry = source_cache.get(layer_index)
                if entry is not None and entry.num_tokens != geometry.num_patches:
                    raise ValueError(
                        f"source cache layer {layer_index} contains {entry.num_tokens} tokens, expected {geometry.num_patches} for this window"
                    )
        active_cache = source_cache
        if cache_source and active_cache is None:
            active_cache = LayerKVCache(
                self.depth,
                identity=self._source_cache_identity(
                    source_state, valid_mask, global_coordinates
                ),
            )
        source_cache_reused = source_cache is not None and any(
            (source_cache.get(layer) is not None for layer in range(self.depth))
        )
        target_cache_reused = active_target_cache is not None and num_history_states > 0
        if active_target_cache is not None:
            expected_history_tokens = num_history_states * geometry.num_patches
            for layer_index in range(self.depth):
                entry = active_target_cache.get(layer_index)
                if num_history_states == 0 and entry is not None:
                    raise ValueError(
                        "empty target_history_cache unexpectedly contains projected K/V"
                    )
                if num_history_states > 0 and entry is None:
                    raise ValueError(
                        f"target-history cache layer {layer_index} is missing committed K/V"
                    )
                if entry is not None and entry.num_tokens != expected_history_tokens:
                    raise ValueError(
                        f"target-history cache layer {layer_index} contains {entry.num_tokens} tokens, expected {expected_history_tokens}"
                    )
        current_target_entries: list[KVCacheEntry] = []
        for layer_index, block in enumerate(self.blocks):
            cached_kv = None if active_cache is None else active_cache.get(layer_index)
            cached_target_kv = (
                None
                if active_target_cache is None
                else active_target_cache.get(layer_index)
            )
            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and (cached_kv is None)
                and (not cache_source)
                and (not cache_target)
            ):

                def checkpointed_block(
                    target_tensor: torch.Tensor,
                    source_tensor: torch.Tensor,
                    *,
                    current_block=block,
                    current_target_history=cached_target_kv,
                    current_incremental=incremental_target,
                ) -> torch.Tensor:
                    return current_block(
                        target_tensor,
                        source_tensor,
                        target_coordinates=target_coordinates,
                        source_coordinates=coordinates,
                        block_causal_mask=block_mask,
                        target_valid_mask=target_valid,
                        source_valid_mask=token_valid,
                        source_kv=None,
                        target_history_kv=current_target_history,
                        incremental_target=current_incremental,
                    )[0]

                hidden = checkpoint(
                    checkpointed_block, hidden, source_hidden, use_reentrant=False
                )
                projected_source_kv = None
                projected_target_kv = None
            else:
                hidden, projected_source_kv, projected_target_kv = block(
                    hidden,
                    source_hidden,
                    target_coordinates=target_coordinates,
                    source_coordinates=coordinates,
                    block_causal_mask=block_mask,
                    target_valid_mask=target_valid,
                    source_valid_mask=token_valid,
                    source_kv=cached_kv,
                    target_history_kv=cached_target_kv,
                    incremental_target=incremental_target,
                    return_target_kv=True,
                )
            if cache_source and active_cache is not None and (cached_kv is None):
                if projected_source_kv is None:
                    raise RuntimeError(
                        "source K/V was not produced for a requested cache"
                    )
                active_cache.set(layer_index, projected_source_kv, detach=True)
            if cache_target:
                if projected_target_kv is None:
                    raise RuntimeError(
                        "target K/V was not produced for a requested cache"
                    )
                current_target_entries.append(projected_target_kv)
        hidden = self.final_norm(hidden)
        current_hidden = hidden[:, -geometry.num_patches :]
        velocity_patches = self.velocity_projection(current_hidden)
        velocity = unpatchify_3d(
            velocity_patches,
            spatial_shape,
            self.patch_size_dhw,
            channels=self.out_channels,
        )
        should_detach = (
            self.detach_benefit_input
            if detach_benefit_input is None
            else bool(detach_benefit_input)
        )
        benefit_score = self.predict_benefit_from_hidden(
            current_hidden, token_fraction, detach_input=should_detach
        )
        if cache_target:
            if active_target_cache is None:
                raise RuntimeError(
                    "cache_target requested without an active target cache"
                )
            active_target_cache.append_state(current_target_entries, detach=True)
        cache_metadata: dict[str, Any] = {
            "num_history_states": num_history_states,
            "num_states": num_states,
            "tokens_per_state": geometry.num_patches,
            "target_tokens": num_states * geometry.num_patches,
            "target_query_tokens": geometry.num_patches
            if incremental_target
            else num_states * geometry.num_patches,
            "source_tokens": geometry.num_patches,
            "source_cache_requested": bool(cache_source),
            "source_cache_reused": bool(source_cache_reused),
            "source_cache": None if active_cache is None else active_cache.metadata(),
            "target_cache_requested": bool(cache_target),
            "target_cache_reused": bool(target_cache_reused),
            "target_history_cache": None
            if active_target_cache is None
            else active_target_cache.metadata(),
        }
        return VolumeCausalDiTOutput(
            velocity=velocity,
            current_hidden=current_hidden,
            benefit_score=benefit_score,
            cache_metadata=cache_metadata,
            source_cache=active_cache,
            target_history_cache=active_target_cache,
        )

    def score_clean_state(
        self,
        clean_state: torch.Tensor,
        source_state: torch.Tensor,
        refinement_step: torch.Tensor | int,
        *,
        history_states: Sequence[torch.Tensor] | torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        global_coordinates: torch.Tensor | None = None,
        source_cache: LayerKVCache | None = None,
        cache_source: bool = False,
        target_history_cache: TargetHistoryKVCache | None = None,
        cache_target: bool = False,
    ) -> VolumeCausalDiTOutput:
        """Encode a clean rollout state without editor gradients, then score it.

        Do not wrap this method itself in ``torch.no_grad`` while training the
        benefit head: only the internal editor encoding is gradient-free.  Returned
        velocity and hidden tensors are detached; ``benefit_score`` retains a graph
        only through the scalar readout.
        """
        with torch.no_grad():
            encoded = self.forward(
                clean_state,
                source_state,
                flow_time=torch.ones(
                    clean_state.shape[0], device=clean_state.device, dtype=torch.float32
                ),
                refinement_step=refinement_step,
                history_states=history_states,
                valid_mask=valid_mask,
                global_coordinates=global_coordinates,
                source_cache=source_cache,
                cache_source=cache_source,
                target_history_cache=target_history_cache,
                cache_target=cache_target,
                detach_benefit_input=True,
            )
            geometry = PatchGrid3D(clean_state.shape[-3:], self.patch_size_dhw)
            token_fraction = self._token_validity(
                valid_mask,
                batch_size=clean_state.shape[0],
                spatial_shape_dhw=tuple(clean_state.shape[-3:]),
                num_patches=geometry.num_patches,
                device=clean_state.device,
            )
        benefit_score = self.predict_benefit_from_hidden(
            encoded.current_hidden.detach(), token_fraction, detach_input=True
        )
        metadata = dict(encoded.cache_metadata)
        metadata["clean_state_benefit_encoding"] = True
        return VolumeCausalDiTOutput(
            velocity=encoded.velocity.detach(),
            current_hidden=encoded.current_hidden.detach(),
            benefit_score=benefit_score,
            cache_metadata=metadata,
            source_cache=encoded.source_cache,
            target_history_cache=encoded.target_history_cache,
        )


__all__ = [
    "SinusoidalTimeEmbedding",
    "VolumeCausalDiT",
    "VolumeCausalDiTBlock",
    "VolumeCausalDiTOutput",
]
