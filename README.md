# Neural Decoding with SNNs and Test-Time Adaptation

Spiking Neural Network (SNN) decoder for primate reaching tasks with unsupervised Test-Time Adaptation (TTA) via KL divergence on membrane potentials.

## Citation

```bibtex
@inproceedings{tang2026mpa,
  title={Test-Time Adaptation of Spiking Neural Networks for Intracortical Neural Decoding using Membrane Potential Alignment},
  author = {Tang, Guangzhi},
  booktitle={2026 International Conference on Artificial Neural Networks (ICANN)},
  pages={1--12},
  year={2026}
}
```

## Environment Setup

Requires Python >= 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and set up the environment
git clone <repo-url> && cd neural_decoding_SNN_TTA
uv sync          # creates .venv and installs all dependencies from the lockfile
```

Key dependencies: `torch`, `snntorch`, `neurobench`, `numpy`, `scipy`, `h5py`.

## Dataset

Data consists of primate reaching neural recordings from [Zenodo](https://zenodo.org/record/583331). Sessions are `.mat` files containing spike times and cursor positions.

The training scripts download data automatically with the `--download` flag. To download manually:

```bash
uv run python -m snn_baseline.download          # downloads all sessions to ./data/
```

## Baseline SNN Training (`snn_baseline/`)

Trains a 3-layer SNN (LIF neurons, 64 hidden units) to decode hand velocity from neural spikes on a single recording session.

### Quick start (single model)

```bash
uv run python -m snn_baseline.main \
    --filename indy_20161005_06.mat \
    --seed 1 \
    --save-dir ./baseline_results \
    --download
```

### Train 5 seeds in parallel (recommended)

Edit `SESSION_FILE` in the script to choose your session, then:

```bash
bash snn_baseline/train_baselines.sh
```

This trains 5 models (seeds 1-5) distributed across available GPUs. Checkpoints and logs are saved to `best_baseline_snn_<session>/`.

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--filename` | `indy_20160622_01.mat` | Recording session file |
| `--epochs` | `10` | Training epochs |
| `--lr` | `0.001` | Learning rate |
| `--hidden-size` | `64` | Hidden layer size |
| `--dropout` | `0.4` | Dropout probability |
| `--window` | `50` | Temporal unrolling steps |
| `--patience` | `10` | Early stopping patience |
| `--download` | off | Auto-download data if missing |
| `--seed` | `42` | Random seed |
| `--save-dir` | `.` | Output directory |

## Test-Time Adaptation (`snn_kl_cost/`)

Adapts a pretrained day-0 model to a new day-k session without labels. Uses LoRA on the first layer and minimizes KL divergence between day-0 and day-k membrane potential distributions.

### Quick start (single adaptation)

```bash
uv run python -m snn_kl_cost.main \
    --checkpoint ./best_baseline_snn_indy_20161005_06/best_model_indy_20161005_06_1.pt \
    --d0-filename indy_20161005_06.mat \
    --dk-filename indy_20161006_02.mat \
    --seed 1 \
    --save-dir ./tta_results
```

### Adapt to all day-k sessions (recommended)

Requires trained baseline models in `best_baseline_snn_<session>/`. Edit `D0_FILE` and `DK_FILES` in the script, then:

```bash
bash snn_kl_cost/train_tta.sh
```

This loops over each day-k session sequentially, training 5 seeds in parallel per session. Results are saved to `tta_snn_<session>/`.

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | — | Path to pretrained day-0 model |
| `--d0-filename` | `indy_20160622_01.mat` | Day-0 session file |
| `--dk-filename` | `indy_20161006_02.mat` | Day-k session file |
| `--lora-rank` | `8` | LoRA rank |
| `--tta-epochs` | `10` | TTA training epochs |
| `--tta-lr` | `0.0005` | TTA learning rate |
| `--tta-batch-size` | `1024` | TTA batch size |
| `--seed` | `42` | Random seed |
| `--save-dir` | `.` | Output directory |

## Project Structure

```
├── snn_baseline/          # Baseline SNN training
│   ├── main.py            # CLI entry point
│   ├── train.py           # Training loop
│   ├── model.py           # SNN3 architecture
│   ├── dataset.py         # Data loading & preprocessing
│   ├── download.py        # Dataset downloader
│   ├── loss.py            # Temporal weighted MSE
│   └── evaluate.py        # Model evaluation
├── snn_kl_cost/           # Test-Time Adaptation
│   ├── main.py            # TTA CLI entry point
│   ├── adapt.py           # TTA adaptation loop
│   ├── model.py           # LoRA-wrapped SNN3
│   ├── lora.py            # LoRA layer implementation
│   └── kl_loss.py         # KL divergence on membrane potentials
├── data/                  # Downloaded .mat files
└── pyproject.toml
```
