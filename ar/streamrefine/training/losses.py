"""Shared reductions for aligned latent volumes."""

from __future__ import annotations

from typing import Any


def per_case_masked(error: Any, valid_mask: Any):
    import torch

    mask = valid_mask.to(device=error.device, dtype=error.dtype)
    while mask.ndim < error.ndim:
        mask = mask.unsqueeze(1)
    mask = torch.broadcast_to(mask, error.shape)
    numerator = (error * mask).flatten(1).sum(dim=1)
    denominator = mask.flatten(1).sum(dim=1)
    if bool((denominator <= 0).any()):
        raise ValueError("Every training case must contain valid latent voxels")
    return numerator / denominator
