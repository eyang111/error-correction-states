#!/usr/bin/env bash
# 1) Decode the dev selection split with every saved checkpoint, 2) keep the one with the best dev accuracy,
# 3) report its queried-box accuracy on the held-out test split. Finished evaluations are skipped on rerun.
#   DEV_SET=boxes_dev_select   2,730 rows (all states of 30 dev samples); DEV_SET=boxes_dev for all 20,020
#   TEST_SET=boxes_test        90,090 rows
#   Extra arguments go to eval_boxes.py, e.g.  bash 4_select_and_test.sh --diffusion_steps 128 --batch_size 64
# Use the same decoding arguments for dev and test; give each setting its own EVAL_DIR.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DEV_SET="${DEV_SET:-boxes_dev_select}"
TEST_SET="${TEST_SET:-boxes_test}"

mapfile -t CANDIDATES < <("$PYTHON" "$SCRIPTS_DIR/select_checkpoint.py" list "$OUTPUT_DIR")
[ "${#CANDIDATES[@]}" -gt 0 ] || { echo "No checkpoints in $OUTPUT_DIR; run 3_train.sh first."; exit 1; }

for line in "${CANDIDATES[@]}"; do
  IFS=$'\t' read -r NAME CKPT <<< "$line"
  if [ -f "$EVAL_DIR/dev/$NAME/metrics.json" ]; then
    echo "dev / $NAME: already evaluated"
    continue
  fi
  bash "$SCRIPTS_DIR/eval_checkpoint.sh" "$CKPT" "$DEV_SET" "$EVAL_DIR/dev/$NAME" "$@"
done

IFS=$'\t' read -r BEST_NAME BEST_CKPT < <("$PYTHON" "$SCRIPTS_DIR/select_checkpoint.py" best "$OUTPUT_DIR" "$EVAL_DIR/dev")
echo "Selected on dev: $BEST_NAME ($BEST_CKPT)"

bash "$SCRIPTS_DIR/eval_checkpoint.sh" "$BEST_CKPT" "$TEST_SET" "$EVAL_DIR/test/$BEST_NAME" "$@"
echo "Test results: $EVAL_DIR/test/$BEST_NAME/metrics.json (dev selection table: $EVAL_DIR/dev/selection.json)"
