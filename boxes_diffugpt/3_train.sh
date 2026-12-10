#!/usr/bin/env bash
# Fine-tune the released DiffuGPT-m on the Boxes training split with DiffuLLaMA's ddm-sft recipe.
# Uses every GPU torch can see (limit with CUDA_VISIBLE_DEVICES). Optional knobs:
#   EPOCHS=20            training epochs (~704 optimizer steps each at the global batch of 128)
#   GLOBAL_BATCH=128     kept fixed across GPU counts; PER_DEVICE_BATCH=... overrides the automatic split
#   EXTRA_ARGS="learning_rate=1e-4 save_steps=500"   any other LLaMA-Factory key
#   WANDB_MODE=online    (default offline; DiffuLLaMA's trainer always calls wandb)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

# A run shorter than save_steps leaves only model.safetensors (no checkpoint-*), so check for both.
if compgen -G "$OUTPUT_DIR/checkpoint-*" >/dev/null || [ -f "$OUTPUT_DIR/model.safetensors" ]; then
  echo "$OUTPUT_DIR already holds a model from an earlier run; training here would overwrite it."
  echo "Use another run name (RUN_NAME for 3_train.sh, CORR_RUN_NAME for 7_train_correction.sh) or delete it first."
  exit 1
fi
mkdir -p "$OUTPUT_DIR"
CONFIG="$OUTPUT_DIR/train_config.yaml"

# shellcheck disable=SC2086  # EXTRA_ARGS is a space-separated list on purpose
"$PYTHON" "$SCRIPTS_DIR/make_train_config.py" \
  --template "$SCRIPTS_DIR/configs/boxes_ddm_sft.yaml" --out "$CONFIG" --llamafactory_dir "$LF_DIR" \
  --model_name_or_path "$BASE_MODEL" --checkpoint_dir "$DIFFUGPT_DIR" --output_dir "$OUTPUT_DIR" \
  --cutoff_len "$CUTOFF_LEN" --global_batch "${GLOBAL_BATCH:-128}" \
  ${PER_DEVICE_BATCH:+--per_device_batch "$PER_DEVICE_BATCH"} ${EPOCHS:+--epochs "$EPOCHS"} \
  --set ${EXTRA_ARGS:-}

NUM_GPUS=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())")
export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_PROJECT="${WANDB_PROJECT:-diffugpt-boxes}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}" LF_DIR

cd "$LF_DIR"  # the config's dataset_dir ("data") is relative to LLaMA-Factory, as in the authors' setup
if [ "$NUM_GPUS" -gt 1 ]; then
  CMD=("$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS"
       "$SCRIPTS_DIR/train_launcher.py" "$CONFIG")
else
  CMD=("$PYTHON" "$SCRIPTS_DIR/train_launcher.py" "$CONFIG")
fi
echo "+ ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "$OUTPUT_DIR/train.log"

echo "Checkpoints are in $OUTPUT_DIR. ${NEXT_HINT:-Next: bash 4_select_and_test.sh}"
