"""Locally anchored ESA residual gates with deterministic initialization."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class EventResidualGate(nn.Module):
    """Apply the adaptive event-wise residual gate used by the Full model."""

    def __init__(self, mode: str, hidden_dim: int):
        super().__init__()
        if mode != "A":
            raise ValueError(f"The release model supports only adaptive gate mode 'A', got: {mode}")
        self.bias = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.weight = nn.Parameter(torch.zeros(1, 2 * hidden_dim))
        self.local_norm = nn.LayerNorm(hidden_dim, eps=1e-5, elementwise_affine=False)
        self.delta_norm = nn.LayerNorm(hidden_dim, eps=1e-5, elementwise_affine=False)
        self.capture = None

    def forward(self, local: torch.Tensor, contextual: torch.Tensor) -> torch.Tensor:
        if local.shape != contextual.shape:
            raise ValueError(f"Event representations must be aligned: {local.shape}, {contextual.shape}")
        # Compute the interpolation and scalar logit in float32 under mixed precision.
        # The projection retains its original input dtype and autocast behavior.
        with torch.autocast(device_type=contextual.device.type, enabled=False):
            anchor = local.float()
            delta = contextual.float() - anchor
            query = torch.cat((self.local_norm(anchor), self.delta_norm(delta)), dim=-1)
            alpha = F.linear(query, self.weight.float(), self.bias.float().view(1)).sigmoid()
            correction = alpha * delta
            mixed = anchor + correction
        if self.capture is not None:
            self.capture(anchor, correction, alpha)
        return mixed.to(contextual.dtype)
