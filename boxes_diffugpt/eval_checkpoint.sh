#!/usr/bin/env bash
# Evaluate one checkpoint on one registered split, with one decoding process per visible GPU.
#   bash eval_checkpoint.sh <checkpoint_dir> <dataset> <out_dir> [eval_boxes.py args, e.g. --diffusion_steps 128]
# cutoff_len is read from the run's train_config.yaml so decoding uses the training layout.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
CKPT="$1"; DATASET="$2"; OUT="$3"; shift 3

CUTOFF="$CUTOFF_LEN"
for cfg in "$CKPT/../train_config.yaml" "$CKPT/train_config.yaml"; do
  if [ -f "$cfg" ]; then
    CUTOFF=$("$PYTHON" -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['cutoff_len'])" "$cfg")
    break
  fi
done

GPUS=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  N=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())")
  for ((i = 0; i < N; i++)); do GPUS+=("$i"); done
fi

mkdir -p "$OUT"
ARGS=(--llamafactory_dir "$LF_DIR" --model_name_or_path "$BASE_MODEL" --checkpoint_dir "$CKPT"
      --dataset "$DATASET" --cutoff_len "$CUTOFF" --out_dir "$OUT")
if [ "${#GPUS[@]}" -le 1 ]; then
  "$PYTHON" "$SCRIPTS_DIR/eval_boxes.py" "${ARGS[@]}" "$@"
else
  echo "Decoding $DATASET with $(basename "$CKPT") on ${#GPUS[@]} GPUs (logs: $OUT/shard*.log)"
  PIDS=()
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" "$PYTHON" "$SCRIPTS_DIR/eval_boxes.py" "${ARGS[@]}" \
      --num_shards "${#GPUS[@]}" --shard_id "$i" "$@" > "$OUT/shard$i.log" 2>&1 &
    PIDS+=($!)
  done
  FAILED=0
  for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=1; done
  if [ "$FAILED" != 0 ]; then
    echo "A decoding shard failed; see $OUT/shard*.log (rerunning resumes where it stopped)."
    exit 1
  fi
  "$PYTHON" "$SCRIPTS_DIR/eval_boxes.py" "${ARGS[@]}" --num_shards "${#GPUS[@]}" --summarize "$@"
fi
