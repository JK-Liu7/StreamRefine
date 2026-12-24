from __future__ import annotations

import torch.nn as nn


class DummyLoss(nn.Module):
    """Inference-only placeholder for VidTok's training loss module."""

    def get_trainable_autoencoder_parameters(self):
        return []

    def get_trainable_parameters(self):
        return []

    def forward(self, *args, **kwargs):
        raise RuntimeError("DummyLoss is only intended for inference.")
