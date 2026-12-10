#!/usr/bin/env bash
# Revision experiment, step 1: episodes with one uncertain object (m=1), 7 boxes, at most 3 objects per box and 4
# commands, written as fixed-length trajectories (see make_revision_data.py) and registered as
# rev_{train,train_fact,dev,test,dev_loss}. Then checks that every example fits in REV_CUTOFF_LEN.
# Arguments go to make_revision_data.py, e.g.
#   bash 9_make_revision_data.sh --train_episodes 80000
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" "$SCRIPTS_DIR/make_revision_data.py" --boxes_repo "$BOXES_REPO_DIR" --llamafactory_dir "$LF_DIR" "$@"
"$PYTHON" "$SCRIPTS_DIR/preflight.py" --llamafactory_dir "$LF_DIR" --model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CLEAN_CKPT" --cutoff_len "$REV_CUTOFF_LEN" --skip_model_check \
  --datasets rev_train,rev_train_fact,rev_dev,rev_test

echo "Next: bash 10_train_revision.sh"
