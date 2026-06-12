#!/bin/bash
# Train 5 baseline SNN models in parallel with different seeds for a single session.
# Usage: bash snn_baseline/train_baselines.sh  (run from repo root)

SESSION_FILE="indy_20161005_06.mat"
SESSION_NAME="${SESSION_FILE%.mat}"
SEEDS=(1 2 3 4 5)
SAVE_DIR="./best_baseline_snn_${SESSION_NAME}"

mkdir -p "$SAVE_DIR"

# Detect number of available GPUs
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No GPUs detected, running all on default device"
    NUM_GPUS=1
fi
echo "Detected $NUM_GPUS GPU(s). Training ${#SEEDS[@]} models in parallel."

PIDS=()
for seed in "${SEEDS[@]}"; do
    GPU_ID=$(( (seed - 1) % NUM_GPUS ))
    LOG_FILE="${SAVE_DIR}/${SESSION_NAME}_seed${seed}.txt"

    echo "Launching seed=$seed on GPU $GPU_ID -> $LOG_FILE"
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU_ID uv run python -m snn_baseline.main \
        --filename "$SESSION_FILE" \
        --seed "$seed" \
        --save-dir "$SAVE_DIR" \
        --download \
        > "$LOG_FILE" 2>&1 &
    PIDS+=($!)
done

echo "Waiting for all training jobs to finish..."
for pid in "${PIDS[@]}"; do
    wait "$pid"
done

echo "Done. Models and logs saved in $SAVE_DIR/"
ls -lh "$SAVE_DIR/"
