#!/bin/bash
# Evaluate the short-run checkpoint on the first 7000 test examples (1000 full box states).
# Writes test_predictions.tsv, metrics.json and eval.log to $OUT.
# Usage: bash scripts/gpt2/eval_short.sh [extra args passed to evaluate_gpt2.py]

set -eo pipefail

DATA=${DATA:-data/boxes-dataset-v1/t5_boxes_nso_exp2_max3}
MODEL=${MODEL:-gpt2-medium}
OUT=${OUT:-outputs/${MODEL}_short}
mkdir -p "$OUT"

"${PYTHON:-python3}" -u src/gpt2/evaluate_gpt2.py \
    --model_path "$OUT/best" \
    --test_file "$DATA/test-t5.jsonl" \
    --output_dir "$OUT" \
    --limit 7000 \
    "$@" 2>&1 | tee "$OUT/eval.log"
