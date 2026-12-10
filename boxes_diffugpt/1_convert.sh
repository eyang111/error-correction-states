#!/usr/bin/env bash
# Convert the Boxes Base split to instruction/output rows and register them in
# DiffuLLaMA/LLaMA-Factory/data/dataset_info.json (boxes_train, boxes_dev, boxes_test,
# boxes_dev_loss, boxes_dev_select). See convert_boxes.py for the exact field mapping.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" "$SCRIPTS_DIR/convert_boxes.py" \
  --boxes_dir "$BOXES_RAW_DIR" \
  --llamafactory_dir "$LF_DIR" "$@"

echo "Next: bash 2_preflight.sh"
