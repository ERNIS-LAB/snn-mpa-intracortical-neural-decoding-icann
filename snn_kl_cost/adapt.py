"""Test-Time Adaptation loop using KL divergence on membrane potentials."""

import copy
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from snn_baseline.model import SNN3
from snn_baseline.dataset import load_primate_reaching_data, PrimateReachingDataset
from snn_baseline.metrics import compute_r2, compute_mse

from .config import TTAConfig
from .model import LoRASNN3, collect_membrane_potentials
from .kl_loss import kl_cost


def get_device(config: TTAConfig) -> torch.device:
    if config.device:
        return torch.device(config.device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_pretrained(config: TTAConfig, device: torch.device) -> SNN3:
    """Load pretrained SNN3 from checkpoint."""
    model = SNN3(
        input_size=config.input_size,
        hidden_size=config.hidden_size,
        output_size=config.output_size,
        tau=config.tau,
        threshold=config.threshold,
        dropout_p=config.dropout,
        device=str(device),
    )
    checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded pretrained model from {config.checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    return model


def evaluate_on_day_k(model, dk_data, config, device):
    """Evaluate a model on day k test split. Returns R2 and MSE."""
    test_dataset = PrimateReachingDataset(
        dk_data["samples"], dk_data["labels"], dk_data["ind_test"],
        1, dk_data["ratio"],
    )
    test_loader = DataLoader(test_dataset, batch_size=len(dk_data["ind_test"]), shuffle=False)

    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.squeeze()

            # Streaming inference (one timestep at a time, maintaining state)
            predictions = _streaming_inference(model, x)
            r2 = compute_r2(predictions.cpu(), y)
            mse = compute_mse(predictions.cpu(), y)

    return r2, mse


def _streaming_inference(model, inputs):
    """Run streaming inference matching snn_baseline/test.py pattern.

    Args:
        model: SNN3 or LoRASNN3 (must have fc1..fc_out, lif1..lif_out, and reset())
        inputs: (timesteps, 1, input_size)

    Returns:
        predictions: (timesteps, 2)
    """
    # Reset membrane state
    if hasattr(model, 'reset'):
        model.reset()

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()
    mem3 = model.lif3.init_leaky()
    mem_out = model.lif_out.init_leaky()

    predictions = []

    for t in range(inputs.shape[0]):
        x = inputs[t].squeeze()

        cur1 = model.fc1(x)
        spk1, mem1 = model.lif1(cur1, mem1)

        cur2 = model.fc2(spk1)
        spk2, mem2 = model.lif2(cur2, mem2)

        cur3 = model.fc3(spk2)
        spk3, mem3 = model.lif3(cur3, mem3)

        cur_out = model.fc_out(spk3)
        _, mem_out = model.lif_out(cur_out, mem_out)

        predictions.append(mem_out.clone())

    return torch.stack(predictions)


def adapt(config: TTAConfig):
    """Run TTA: adapt pretrained day 0 model to day k using KL on membrane potentials."""

    # Setup
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = get_device(config)
    print(f"Device: {device}")

    # Load pretrained model
    pretrained = load_pretrained(config, device)

    # Load day 0 and day k data
    d0_data = load_primate_reaching_data(
        data_dir=config.data_dir,
        filename=config.d0_filename,
        bin_width=config.bin_width,
        stride=config.stride,
        download=False,
    )
    dk_data = load_primate_reaching_data(
        data_dir=config.data_dir,
        filename=config.dk_filename,
        bin_width=config.bin_width,
        stride=config.stride,
        download=False,
    )

    # Evaluate baseline (pretrained on day k without adaptation)
    print("\n--- Baseline (no adaptation) on day k ---")
    baseline_r2, baseline_mse = evaluate_on_day_k(pretrained, dk_data, config, device)
    print(f"  R2: {baseline_r2:.6f}  MSE: {baseline_mse:.6f}")

    # Create LoRA-adapted model
    lora_model = LoRASNN3(pretrained, rank=config.lora_rank)
    lora_model.to(device)

    # Print LoRA parameter count
    lora_params = lora_model.lora_parameters()
    n_lora = sum(p.numel() for p in lora_params)
    n_total = sum(p.numel() for p in lora_model.parameters())
    print(f"\nLoRA parameters: {n_lora} / {n_total} total ({100*n_lora/n_total:.1f}%)")

    # Data loaders for TTA
    # Day 0: use training split
    d0_dataset = PrimateReachingDataset(
        d0_data["samples"], d0_data["labels"], d0_data["ind_train"],
        config.window, d0_data["ratio"],
    )
    d0_loader = DataLoader(d0_dataset, batch_size=config.tta_batch_size, shuffle=True, drop_last=True)

    # Day k: use all indices (train + val + test), no labels needed
    dk_all_indices = dk_data["ind_train"] # + dk_data["ind_test"]
    dk_dataset = PrimateReachingDataset(
        dk_data["samples"], dk_data["labels"], dk_all_indices,
        config.window, dk_data["ratio"],
    )
    dk_loader = DataLoader(dk_dataset, batch_size=config.tta_batch_size, shuffle=True, drop_last=True)

    # Day k validation split for early stopping
    dk_val_dataset = PrimateReachingDataset(
        dk_data["samples"], dk_data["labels"], dk_data["ind_val"],
        config.window, dk_data["ratio"],
    )
    dk_val_loader = DataLoader(dk_val_dataset, batch_size=config.tta_batch_size, shuffle=False)

    # Optimizer: only LoRA parameters
    optimizer = torch.optim.AdamW(lora_params, lr=config.tta_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.tta_epochs)

    # TTA training loop with early stopping on validation KL loss
    print(f"\n--- TTA Training ({config.tta_epochs} epochs, patience={config.patience}) ---")
    best_val_loss = float("inf")
    best_state_dict = copy.deepcopy(lora_model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(config.tta_epochs):
        # --- Training ---
        lora_model.train()
        epoch_loss = 0.0
        n_batches = 0

        d0_iter = iter(d0_loader)
        for (x_dk, _) in dk_loader:
            try:
                x_d0, _ = next(d0_iter)
            except StopIteration:
                d0_iter = iter(d0_loader)
                x_d0, _ = next(d0_iter)

            x_d0 = x_d0.to(device)
            x_dk = x_dk.to(device)

            with torch.no_grad():
                d0_mems = collect_membrane_potentials(pretrained, x_d0)

            dk_result = lora_model.forward_with_membrane(x_dk)

            loss = torch.tensor(0.0, device=device)
            for i, key in enumerate(["mem1", "mem2", "mem3"]):
                d0_flat = d0_mems[key].reshape(-1, config.hidden_size)
                dk_flat = dk_result[key].reshape(-1, config.hidden_size)
                loss = loss + config.layer_weights[i] * kl_cost(d0_flat, dk_flat)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches if n_batches > 0 else 0.0

        # --- Validation KL loss ---
        lora_model.eval()
        val_loss = 0.0
        val_batches = 0
        d0_iter = iter(d0_loader)
        with torch.no_grad():
            for (x_dk_val, _) in dk_val_loader:
                try:
                    x_d0, _ = next(d0_iter)
                except StopIteration:
                    d0_iter = iter(d0_loader)
                    x_d0, _ = next(d0_iter)

                x_d0 = x_d0.to(device)
                x_dk_val = x_dk_val.to(device)

                d0_mems = collect_membrane_potentials(pretrained, x_d0)
                dk_result = lora_model.forward_with_membrane(x_dk_val)

                batch_loss = torch.tensor(0.0, device=device)
                # for i, key in enumerate(["mem1", "mem2", "mem3"]):
                for i, key in enumerate(["mem1"]):
                    d0_flat = d0_mems[key].reshape(-1, config.hidden_size)
                    dk_flat = dk_result[key].reshape(-1, config.hidden_size)
                    batch_loss = batch_loss + config.layer_weights[i] * kl_cost(d0_flat, dk_flat)

                val_loss += batch_loss.item()
                val_batches += 1

        avg_val_loss = val_loss / val_batches if val_batches > 0 else 0.0

        # --- Early stopping ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state_dict = copy.deepcopy(lora_model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        r2, mse = evaluate_on_day_k(lora_model, dk_data, config, device)
        current_lr = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch+1:3d} | LR: {current_lr:.6f} | Train KL: {avg_loss:.4f} | Val KL: {avg_val_loss:.4f} | R2: {r2:.6f} | MSE: {mse:.6f}")
        scheduler.step()

        if epochs_without_improvement >= config.patience:
            print(f"  Early stopping at epoch {epoch+1} (patience={config.patience})")
            break

    # Restore best model
    lora_model.load_state_dict(best_state_dict)

    # Final evaluation
    print("\n--- Final Evaluation on day k ---")
    adapted_r2, adapted_mse = evaluate_on_day_k(lora_model, dk_data, config, device)
    print(f"  Baseline R2: {baseline_r2:.6f}  MSE: {baseline_mse:.6f}")
    print(f"  Adapted  R2: {adapted_r2:.6f}  MSE: {adapted_mse:.6f}")
    print(f"  Delta    R2: {adapted_r2 - baseline_r2:+.6f}")

    # Save adapted model
    save_dir = config.save_dir or "."
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"tta_lora_{config.dk_filename.replace('.mat', '')}_{config.seed}.pt")
    torch.save({
        "lora_state_dict": {k: v for k, v in lora_model.state_dict().items() if "lora" in k},
        "config": config,
        "baseline_r2": baseline_r2,
        "adapted_r2": adapted_r2,
        "baseline_mse": baseline_mse,
        "adapted_mse": adapted_mse,
    }, save_path)
    print(f"\nSaved adapted model to {save_path}")

    return {
        "baseline_r2": baseline_r2,
        "adapted_r2": adapted_r2,
        "baseline_mse": baseline_mse,
        "adapted_mse": adapted_mse,
    }
