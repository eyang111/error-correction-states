#!/usr/bin/env bash
set -eu
unzip -qn -P iamnotaLM data/boxes-dataset-v1.zip 'boxes-dataset-v1/t5_boxes_nso_exp2_max3/*' -d data/
wc -l data/boxes-dataset-v1/t5_boxes_nso_exp2_max3/{train,dev,test}-t5.jsonl
