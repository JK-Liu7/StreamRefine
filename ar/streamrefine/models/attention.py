"""Attention primitives for block-causal refinement states."""

from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from .kv_cache import KVCacheEntry
from .rope3d import apply_rope_3d


def build_state_block_causal_mask(
    num_states: int, tokens_per_state: int, *, device: torch.device | str | None = None
) -> torch.Tensor:
    """Return ``[S*N,S*N]`` bool mask where ``True`` means attention is allowed.

    All tokens within one complete state see each other bidirectionally.  A query
    in state ``i`` sees every committed state ``j <= i`` and no future state.
    """
    num_states = int(num_states)
    tokens_per_state = int(tokens_per_state)
    if num_states <= 0 or tokens_per_state <= 0:
        raise ValueError(
            f"num_states and tokens_per_state must be positive, got {num_states}, {tokens_per_state}"
        )
    state_ids = torch.arange(num_states, device=device).repeat_interleave(
        tokens_per_state
    )
    query_state = state_ids[:, None]
    key_state = state_ids[None, :]
    return key_state <= query_state


@dataclass
class AttentionOutput:
    hidden: torch.Tensor
    projected_kv: KVCacheEntry
    attention_weights: torch.Tensor | None = None


class MultiHeadAttention(nn.Module):
    """Self/cross attention with optional global 3D RoPE and projected K/V reuse."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        num_heads = int(num_heads)
        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("hidden_dim and num_heads must be positive")
        if hidden_dim % num_heads:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must lie in [0,1), got {dropout}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.rope_base = float(rope_base)
        self.dropout = float(dropout)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=bias)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        return tensor.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(
            1, 2
        )

    def project_kv(
        self,
        context: torch.Tensor,
        *,
        key_coordinates: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> KVCacheEntry:
        if context.ndim != 3 or context.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"context must be [B,N,{self.hidden_dim}], got {tuple(context.shape)}"
            )
        key = self._split_heads(self.key(context))
        value = self._split_heads(self.value(context))
        if key_coordinates is not None:
            key = apply_rope_3d(key, key_coordinates, base=self.rope_base)
        if key_valid_mask is not None:
            expected = (context.shape[0], context.shape[1])
            if key_valid_mask.shape != expected:
                raise ValueError(
                    f"key_valid_mask must be {expected}, got {tuple(key_valid_mask.shape)}"
                )
            key_valid_mask = key_valid_mask.to(device=context.device, dtype=torch.bool)
        return KVCacheEntry(key=key, value=value, valid_mask=key_valid_mask)

    def _validate_cached_kv(self, cache: KVCacheEntry, batch_size: int) -> None:
        if cache.key.shape[0] != batch_size:
            raise ValueError(
                f"cached K/V batch {cache.key.shape[0]} does not match query batch {batch_size}"
            )
        if cache.key.shape[1] != self.num_heads or cache.key.shape[3] != self.head_dim:
            raise ValueError(
                f"cached K/V head geometry does not match attention configuration: {tuple(cache.key.shape)} vs heads={self.num_heads}, head_dim={self.head_dim}"
            )

    def forward(
        self,
        query: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        query_coordinates: torch.Tensor | None = None,
        key_coordinates: torch.Tensor | None = None,
        allowed_mask: torch.Tensor | None = None,
        query_valid_mask: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        precomputed_kv: KVCacheEntry | None = None,
        return_attention_weights: bool = False,
    ) -> AttentionOutput:
        if query.ndim != 3 or query.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"query must be [B,N,{self.hidden_dim}], got {tuple(query.shape)}"
            )
        batch, query_tokens, _ = query.shape
        projected_query = self._split_heads(self.query(query))
        if query_coordinates is not None:
            projected_query = apply_rope_3d(
                projected_query, query_coordinates, base=self.rope_base
            )
        if precomputed_kv is not None:
            if context is not None:
                raise ValueError("context and precomputed_kv are mutually exclusive")
            self._validate_cached_kv(precomputed_kv, batch)
            if precomputed_kv.key.device != projected_query.device:
                raise ValueError(
                    f"cached K/V device {precomputed_kv.key.device} does not match query device {projected_query.device}"
                )
            projected_kv = precomputed_kv
            if precomputed_kv.key.dtype != projected_query.dtype:
                projected_kv = KVCacheEntry(
                    key=precomputed_kv.key.to(dtype=projected_query.dtype),
                    value=precomputed_kv.value.to(dtype=projected_query.dtype),
                    valid_mask=precomputed_kv.valid_mask,
                )
            if key_valid_mask is not None:
                raise ValueError("key_valid_mask is already part of precomputed_kv")
        else:
            context = query if context is None else context
            projected_kv = self.project_kv(
                context, key_coordinates=key_coordinates, key_valid_mask=key_valid_mask
            )
        key = projected_kv.key
        value = projected_kv.value
        key_tokens = key.shape[2]
        allowed = torch.ones(
            (batch, query_tokens, key_tokens), device=query.device, dtype=torch.bool
        )
        if allowed_mask is not None:
            if allowed_mask.ndim == 2 and allowed_mask.shape == (
                query_tokens,
                key_tokens,
            ):
                allowed &= allowed_mask.to(
                    device=query.device, dtype=torch.bool
                ).unsqueeze(0)
            elif allowed_mask.ndim == 3 and allowed_mask.shape == (
                batch,
                query_tokens,
                key_tokens,
            ):
                allowed &= allowed_mask.to(device=query.device, dtype=torch.bool)
            else:
                raise ValueError(
                    f"allowed_mask must be [Nq,Nk] or [B,Nq,Nk], got {tuple(allowed_mask.shape)}"
                )
        if projected_kv.valid_mask is not None:
            allowed &= projected_kv.valid_mask[:, None, :].to(device=query.device)
        row_has_key = allowed.any(dim=-1, keepdim=True)
        safe_allowed = allowed.clone()
        safe_allowed[..., 0:1] |= ~row_has_key
        weights = None
        if not return_attention_weights and hasattr(F, "scaled_dot_product_attention"):
            attended = F.scaled_dot_product_attention(
                projected_query,
                key,
                value,
                attn_mask=safe_allowed[:, None],
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
            attended = attended * row_has_key[:, None].to(dtype=attended.dtype)
        else:
            scores = torch.matmul(projected_query, key.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(
                ~safe_allowed[:, None], torch.finfo(scores.dtype).min
            )
            weights = torch.softmax(scores, dim=-1)
            weights = weights * allowed[:, None].to(dtype=weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(weights.dtype).eps
            )
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            attended = torch.matmul(weights, value)
        attended = (
            attended.transpose(1, 2)
            .contiguous()
            .reshape(batch, query_tokens, self.hidden_dim)
        )
        hidden = self.output(attended)
        if query_valid_mask is not None:
            if query_valid_mask.shape != (batch, query_tokens):
                raise ValueError(
                    f"query_valid_mask must be {(batch, query_tokens)}, got {tuple(query_valid_mask.shape)}"
                )
            hidden = hidden * query_valid_mask.to(
                device=hidden.device, dtype=hidden.dtype
            ).unsqueeze(-1)
        return AttentionOutput(
            hidden=hidden, projected_kv=projected_kv, attention_weights=weights
        )


__all__ = ["AttentionOutput", "MultiHeadAttention", "build_state_block_causal_mask"]
