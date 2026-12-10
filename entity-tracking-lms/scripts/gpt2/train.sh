#!/usr/bin/env bash
set -eo pipefail

DATA=${DATA:-data/boxes-dataset-v1/t5_boxes_nso_exp2_max3}
MODEL=${MODEL:-gpt2-medium}
OUT=${OUT:-outputs/${MODEL}}
BF16=${BF16---bf16}
mkdir -p "$OUT"

"${PYTHON:-python3}" -u src/gpt2/train_gpt2.py \
    --model_name "$MODEL" \
    --train_file "$DATA/train-t5.jsonl" \
    --dev_file "$DATA/dev-t5.jsonl" \
    --output_dir "$OUT" \
    --num_epochs 1 \
    --batch_size 16 \
    --lr 5e-5 \
    --eval_every 1000 \
    --dev_subset 2000 \
    --eval_batch_size 128 \
    --resume \
    $BF16 \
    "$@" 2>&1 | tee -a "$OUT/train.log"
