#!/usr/bin/env bash
# Revision experiment, step 2: fine-tune the clean Boxes checkpoint on rev_train only (input -> whole trajectory;
# nothing revision-specific: no facts, no edits), into a new folder so the clean checkpoint is untouched.
# Runs 3_train.sh with these changes:
#   starts from CLEAN_CKPT instead of the released DiffuGPT-m; cutoff REV_CUTOFF_LEN (480); EPOCHS=3 (~313 steps
#   each at the global batch of 128); 32 sequences per GPU (480-token sequences need about twice the memory of the
#   clean run's; PER_DEVICE_BATCH=16 if it still runs out); learning rate 1e-4 with 100 warmup steps;
#   diffusion loss on rev_dev_loss every 100 steps.
# Override with EXTRA_ARGS="key=value ..." (later keys win), REV_RUN_NAME, EPOCHS, PER_DEVICE_BATCH.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[ -f "$CLEAN_CKPT/model.safetensors" ] || { echo "No model.safetensors in CLEAN_CKPT=$CLEAN_CKPT"; exit 1; }

export RUN_NAME="${REV_RUN_NAME:-diffugpt-m-revision}"
export OUTPUT_DIR="$WORK/outputs/$RUN_NAME"
export DIFFUGPT_DIR="$CLEAN_CKPT" CUTOFF_LEN="$REV_CUTOFF_LEN" EPOCHS="${EPOCHS:-3}"
export PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-32}"
export EXTRA_ARGS="dataset=rev_train eval_dataset=rev_dev_loss learning_rate=1e-4 warmup_steps=100 eval_steps=100 ${EXTRA_ARGS:-}"
export NEXT_HINT="Next (go/no-go): bash 11_eval_revision.sh $OUTPUT_DIR --limit 300 --modes none,regenerate"
bash "$HERE/3_train.sh"
