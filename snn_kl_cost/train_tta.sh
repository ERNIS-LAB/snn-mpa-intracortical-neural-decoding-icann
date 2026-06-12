#!/bin/bash
# Train TTA models for multiple day-k sessions using 5 day-0 pretrained models.
# Each day-k trains 5 seeds in parallel; day-k sessions run sequentially.
# Usage: bash snn_kl_cost/train_tta.sh  (run from repo root)

# --- Configuration ---
D0_FILE="indy_20161005_06.mat"
D0_NAME="${D0_FILE%.mat}"
SEEDS=(1 2 3 4 5)
BASELINE_DIR="./best_baseline_snn_${D0_NAME}"

DK_FILES=(
    "indy_20161006_02.mat"
    "indy_20161007_02.mat"
    "indy_20161011_03.mat"
    "indy_20161013_03.mat"
    "indy_20161014_04.mat"
    "indy_20161017_02.mat"
    "indy_20161024_03.mat"
    "indy_20161025_04.mat"
    "indy_20161026_03.mat"
    "indy_20161027_03.mat"
)

SAVE_DIR="./tta_snn_${D0_NAME}"
mkdir -p "$SAVE_DIR"

# Detect number of available GPUs
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No GPUs detected, running all on default device"
    NUM_GPUS=1
fi
echo "Detected $NUM_GPUS GPU(s). Seeds per day-k: ${#SEEDS[@]}"

# --- Sequential loop over day-k sessions ---
for dk_file in "${DK_FILES[@]}"; do
    DK_NAME="${dk_file%.mat}"
    echo "=== TTA for day-k: $DK_NAME (day-0: $D0_NAME) ==="

    PIDS=()
    for seed in "${SEEDS[@]}"; do
        GPU_ID=$(( (seed - 1) % NUM_GPUS ))
        CHECKPOINT="${BASELINE_DIR}/best_model_${D0_NAME}_${seed}.pt"
        LOG_FILE="${SAVE_DIR}/${DK_NAME}_seed${seed}.txt"

        echo "  Launching seed=$seed on GPU $GPU_ID -> $LOG_FILE"
        PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU_ID uv run python -m snn_kl_cost.main \
            --checkpoint "$CHECKPOINT" \
            --d0-filename "$D0_FILE" \
            --dk-filename "$dk_file" \
            --seed "$seed" \
            --save-dir "$SAVE_DIR" \
            > "$LOG_FILE" 2>&1 &
        PIDS+=($!)
    done

    echo "  Waiting for all seeds to finish for $DK_NAME..."
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done
    echo "  Done with $DK_NAME"
done

echo "All TTA training complete. Results in $SAVE_DIR/"
ls -lh "$SAVE_DIR/"
