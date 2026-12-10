#!/usr/bin/env bash
set -eu
FULL_OUT="${OUT:-outputs/gpt2-medium}"
unzip -q -n -P iamnotaLM model-outputs/model-outputs.zip 'model-outputs/t5_boxes_nso_exp2_max3/t5/*' 'model-outputs/t5_boxes_nso_exp2_max3/t5-random-init/*' -d model-outputs/
PLOTS="${FULL_OUT}/plots"
"${PYTHON:-python3}" src/gpt2/plot_results.py \
    --run "GPT-2 (full run)=${FULL_OUT}" \
    --t5_dir model-outputs/model-outputs/t5_boxes_nso_exp2_max3 \
    --t5_variants t5,t5-random-init \
    --test_file data/boxes-dataset-v1/t5_boxes_nso_exp2_max3/test-t5.jsonl \
    --output_dir "$PLOTS"
