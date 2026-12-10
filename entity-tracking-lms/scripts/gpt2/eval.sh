#!/usr/bin/env bash
set -eo pipefail

DATA=${DATA:-data/boxes-dataset-v1/t5_boxes_nso_exp2_max3}
MODEL=${MODEL:-gpt2-medium}
OUT=${OUT:-outputs/${MODEL}}
mkdir -p "$OUT"

"${PYTHON:-python3}" -u src/gpt2/evaluate_gpt2.py \
    --model_path "$OUT/best" \
    --test_file "$DATA/test-t5.jsonl" \
    --output_dir "$OUT" \
    --batch_size 128 \
    "$@" 2>&1 | tee "$OUT/eval.log"
