"""LoRA-adapted SNN3 with membrane potential capture for TTA."""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

from snn_baseline.model import SNN3
from .lora import LoRALinear


class LoRASNN3(nn.Module):
    """SNN3 with LoRA on hidden linear layers and membrane potential capture.

    Wraps a pretrained SNN3: fc1, fc2, fc3 get LoRA adaptation,
    fc_out and all LIF layers remain frozen. At initialization the LoRA
    delta is zero so outputs match the pretrained model exactly.
    """

    def __init__(self, pretrained: SNN3, rank: int = 4):
        super().__init__()

        # Freeze all pretrained parameters
        for p in pretrained.parameters():
            p.requires_grad_(False)

        # Wrap hidden fc layers with LoRA
        self.fc1 = LoRALinear(pretrained.fc1, rank=rank)
        self.fc2 = pretrained.fc2 # LoRALinear(pretrained.fc2, rank=rank)
        self.fc3 = pretrained.fc3 # LoRALinear(pretrained.fc3, rank=rank)

        # Output layer: frozen, no LoRA
        self.fc_out = pretrained.fc_out

        # LIF neurons (shared references, no trainable params)
        self.lif1 = pretrained.lif1
        self.lif2 = pretrained.lif2
        self.lif3 = pretrained.lif3
        self.lif_out = pretrained.lif_out

        self.hidden_size = pretrained.hidden_size

    def lora_parameters(self):
        """Return only the trainable LoRA parameters."""
        params = [self.fc1.lora_A, self.fc1.lora_B]
        # for fc in [self.fc1, self.fc2, self.fc3]:
        #     params.extend([fc.lora_A, fc.lora_B])
        return params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass (same interface as SNN3.forward).

        Args:
            x: (batch, channels, window)

        Returns:
            Membrane potential output, shape (batch, 2, window)
        """
        window = x.shape[2]

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem_out = self.lif_out.init_leaky()

        mem_rec = []

        for step in range(window):
            cur1 = self.fc1(x[:, :, step])
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)

            cur_out = self.fc_out(spk3)
            _, mem_out = self.lif_out(cur_out, mem_out)

            mem_rec.append(mem_out)

        return torch.stack(mem_rec, dim=2)

    def forward_with_membrane(self, x: torch.Tensor) -> dict:
        """Forward pass capturing membrane potentials of hidden LIF layers.

        Args:
            x: (batch, channels, window)

        Returns:
            Dictionary with:
                'predictions': (batch, 2, window)
                'mem1': (batch, window, hidden_size)
                'mem2': (batch, window, hidden_size)
                'mem3': (batch, window, hidden_size)
        """
        window = x.shape[2]

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem_out = self.lif_out.init_leaky()

        mem_rec = []
        mem1_rec, mem2_rec, mem3_rec = [], [], []

        for step in range(window):
            cur1 = self.fc1(x[:, :, step])
            spk1, mem1 = self.lif1(cur1, mem1)
            mem1_rec.append(mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            mem2_rec.append(mem2)

            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)
            mem3_rec.append(mem3)

            cur_out = self.fc_out(spk3)
            _, mem_out = self.lif_out(cur_out, mem_out)
            mem_rec.append(mem_out)

        return {
            "predictions": torch.stack(mem_rec, dim=2),
            "mem1": torch.stack(mem1_rec, dim=1),  # (batch, window, hidden)
            "mem2": torch.stack(mem2_rec, dim=1),
            "mem3": torch.stack(mem3_rec, dim=1),
        }


def collect_membrane_potentials(model: SNN3, x: torch.Tensor) -> dict:
    """Run frozen SNN3 and collect membrane potentials (no grad).

    Used to get day 0 reference membrane potentials.

    Args:
        model: Pretrained SNN3 (should be in eval mode)
        x: (batch, channels, window)

    Returns:
        Dictionary with mem1, mem2, mem3 each of shape (batch, window, hidden_size)
    """
    window = x.shape[2]

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()
    mem3 = model.lif3.init_leaky()
    mem_out = model.lif_out.init_leaky()

    mem1_rec, mem2_rec, mem3_rec = [], [], []

    for step in range(window):
        cur1 = model.fc1(x[:, :, step])
        spk1, mem1 = model.lif1(cur1, mem1)
        mem1_rec.append(mem1)

        cur2 = model.fc2(spk1)
        spk2, mem2 = model.lif2(cur2, mem2)
        mem2_rec.append(mem2)

        cur3 = model.fc3(spk2)
        spk3, mem3 = model.lif3(cur3, mem3)
        mem3_rec.append(mem3)

        cur_out = model.fc_out(spk3)
        _, mem_out = model.lif_out(cur_out, mem_out)

    return {
        "mem1": torch.stack(mem1_rec, dim=1),
        "mem2": torch.stack(mem2_rec, dim=1),
        "mem3": torch.stack(mem3_rec, dim=1),
    }
