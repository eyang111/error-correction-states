#!/usr/bin/env bash
# Before launching: token lengths vs CUTOFF_LEN, decode of one of the longest examples (initial boxes,
# final query and answer must all survive), and a check that the DiffuGPT-m weights really load.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" "$SCRIPTS_DIR/preflight.py" \
  --llamafactory_dir "$LF_DIR" \
  --model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$DIFFUGPT_DIR" \
  --cutoff_len "$CUTOFF_LEN" "$@"

echo "Next: bash 3_train.sh"
