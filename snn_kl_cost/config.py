"""Configuration for TTA with KL divergence and LoRA."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TTAConfig:
    # Pretrained model
    checkpoint_path: str = "best_model_aug_indy_20160622_01_42.pt"

    # Data
    data_dir: str = "./data"
    d0_filename: str = "indy_20160622_01.mat"
    dk_filename: str = "indy_20161006_02.mat"

    # LoRA
    lora_rank: int = 8

    # TTA training
    tta_epochs: int = 10
    tta_lr: float = 0.0005
    tta_batch_size: int = 1024
    patience: int = 10

    # KL loss
    layer_weights: list = field(default_factory=lambda: [1.0, 0, 0]) # list = field(default_factory=lambda: [1.0, 1.0, 1.0])

    # SNN architecture (must match pretrained model)
    input_size: int = 96
    hidden_size: int = 64
    output_size: int = 2
    tau: float = 0.96
    threshold: float = 1.0
    window: int = 50
    dropout: float = 0.2

    # Data processing
    bin_width: float = 0.004
    stride: float = 0.004

    # Misc
    seed: int = 42
    device: Optional[str] = None
    save_dir: Optional[str] = None
