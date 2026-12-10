#!/usr/bin/env bash
# Correction experiment, step 1: true trajectories with one add/remove/move error per step, split by trajectory,
# turned into teacher-forced CORRECT / INCORRECT examples and registered as boxes_corr_{train,dev,test,dev_loss}.
# Then checks that every example fits in CORR_CUTOFF_LEN. Arguments go to make_correction_data.py, e.g.
#   bash 5_make_correction_data.sh --errors add,remove,move,swap
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

"$PYTHON" "$SCRIPTS_DIR/make_correction_data.py" --boxes_repo "$BOXES_REPO_DIR" --llamafactory_dir "$LF_DIR" "$@"
"$PYTHON" "$SCRIPTS_DIR/preflight.py" --llamafactory_dir "$LF_DIR" --model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CLEAN_CKPT" --cutoff_len "$CORR_CUTOFF_LEN" --skip_model_check \
  --datasets boxes_corr_train,boxes_corr_dev,boxes_corr_test

echo "Next (step 2): bash 6_eval_correction.sh $CLEAN_CKPT tracker"
