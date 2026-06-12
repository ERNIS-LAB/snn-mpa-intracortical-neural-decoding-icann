"""Low-Rank Adaptation (LoRA) for nn.Linear layers."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a trainable low-rank delta.

    The effective weight is: W_frozen + A @ B
    At initialization A is zero so the output matches the original layer exactly.
    """

    def __init__(self, original_linear: nn.Linear, rank: int = 4):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        # Freeze original weight
        self.weight = original_linear.weight
        self.weight.requires_grad_(False)

        # Clamp rank to not exceed matrix dimensions
        rank = min(rank, self.in_features, self.out_features)
        self.rank = rank

        # LoRA matrices: A @ B has shape (out_features, in_features)
        # A initialized to zero so initial delta is zero
        self.lora_A = nn.Parameter(torch.zeros(self.out_features, rank))
        # B initialized with Kaiming uniform
        self.lora_B = nn.Parameter(torch.empty(rank, self.in_features))
        nn.init.kaiming_uniform_(self.lora_B, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight + self.lora_A @ self.lora_B)
