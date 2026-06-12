"""CLI entry point for SNN TTA with KL divergence and LoRA."""

import argparse

from .config import TTAConfig
from .adapt import adapt


def main():
    parser = argparse.ArgumentParser(description="SNN Test-Time Adaptation via KL + LoRA")

    # Pretrained model
    parser.add_argument("--checkpoint", type=str, default=TTAConfig.checkpoint_path,
                        help="Path to pretrained day 0 checkpoint")

    # Data
    parser.add_argument("--data-dir", type=str, default=TTAConfig.data_dir)
    parser.add_argument("--d0-filename", type=str, default=TTAConfig.d0_filename,
                        help="Day 0 data file")
    parser.add_argument("--dk-filename", type=str, default=TTAConfig.dk_filename,
                        help="Day k data file (adaptation target)")

    # LoRA
    parser.add_argument("--lora-rank", type=int, default=TTAConfig.lora_rank)

    # TTA training
    parser.add_argument("--tta-epochs", type=int, default=TTAConfig.tta_epochs)
    parser.add_argument("--tta-lr", type=float, default=TTAConfig.tta_lr)
    parser.add_argument("--tta-batch-size", type=int, default=TTAConfig.tta_batch_size)

    # SNN architecture
    parser.add_argument("--input-size", type=int, default=96, help="Input size")
    parser.add_argument("--hidden-size", type=int, default=TTAConfig.hidden_size)
    parser.add_argument("--window", type=int, default=TTAConfig.window)
    parser.add_argument("--tau", type=float, default=TTAConfig.tau)
    parser.add_argument("--threshold", type=float, default=TTAConfig.threshold)

    # Misc
    parser.add_argument("--seed", type=int, default=TTAConfig.seed)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)

    args = parser.parse_args()

    config = TTAConfig(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        d0_filename=args.d0_filename,
        dk_filename=args.dk_filename,
        lora_rank=args.lora_rank,
        tta_epochs=args.tta_epochs,
        tta_lr=args.tta_lr,
        tta_batch_size=args.tta_batch_size,
        input_size=args.input_size,
        hidden_size=args.hidden_size,
        window=args.window,
        tau=args.tau,
        threshold=args.threshold,
        seed=args.seed,
        device=args.device,
        save_dir=args.save_dir,
    )

    adapt(config)


if __name__ == "__main__":
    main()
