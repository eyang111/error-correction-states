#!/bin/bash
# Short GPT-2 training run on the Base split, for checking the pipeline end to end.
# ~10k training examples, 500 optimizer steps: about 5-10 min on a Colab T4, much longer on CPU.
# Usage: bash scripts/gpt2/train_short.sh [extra args passed to train_gpt2.py]

set -eo pipefail

DATA=${DATA:-data/boxes-dataset-v1/t5_boxes_nso_exp2_max3}
MODEL=${MODEL:-gpt2-medium}
OUT=${OUT:-outputs/${MODEL}_short}
mkdir -p "$OUT"

"${PYTHON:-python3}" -u src/gpt2/train_gpt2.py \
    --model_name "$MODEL" \
    --train_file "$DATA/train-t5.jsonl" \
    --dev_file "$DATA/dev-t5.jsonl" \
    --output_dir "$OUT" \
    --train_limit 10000 \
    --max_steps 500 \
    --batch_size 16 \
    --lr 5e-5 \
    --eval_every 250 \
    --dev_subset 500 \
    --log_every 25 \
    "$@" 2>&1 | tee "$OUT/train.log"
