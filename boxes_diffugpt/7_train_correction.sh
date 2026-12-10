#!/usr/bin/env bash
# Correction experiment, step 3: fine-tune the clean Boxes checkpoint on boxes_corr_train only (dev and test stay
# held out), into a new folder so the clean checkpoint is untouched. Runs 3_train.sh with these changes:
#   starts from CLEAN_CKPT instead of the released DiffuGPT-m; cutoff CORR_CUTOFF_LEN (320); EPOCHS=1;
#   learning rate 1e-4 with 100 warmup steps (one epoch is ~750 steps, fewer than the clean recipe's 2,000
#   warmup steps); diffusion loss logged on boxes_corr_dev_loss.
# Override with EXTRA_ARGS="key=value ..." (later keys win), CORR_RUN_NAME, EPOCHS, PER_DEVICE_BATCH.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[ -f "$CLEAN_CKPT/model.safetensors" ] || { echo "No model.safetensors in CLEAN_CKPT=$CLEAN_CKPT"; exit 1; }

export RUN_NAME="${CORR_RUN_NAME:-diffugpt-m-correction-full}"
export OUTPUT_DIR="$WORK/outputs/$RUN_NAME"
export DIFFUGPT_DIR="$CLEAN_CKPT" CUTOFF_LEN="$CORR_CUTOFF_LEN" EPOCHS="${EPOCHS:-1}"
export EXTRA_ARGS="dataset=boxes_corr_train eval_dataset=boxes_corr_dev_loss learning_rate=1e-4 warmup_steps=100 ${EXTRA_ARGS:-}"
export NEXT_HINT="Next (step 4): bash 6_eval_correction.sh $OUTPUT_DIR direct"
bash "$HERE/3_train.sh"
