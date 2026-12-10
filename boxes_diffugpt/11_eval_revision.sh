#!/usr/bin/env bash
# Revision experiment, step 3: draft -> late fact -> revise, scored against the true trajectory (eval_revision.py).
#   bash 11_eval_revision.sh <checkpoint_dir> [eval_revision.py args]
#       go/no-go:  --limit 300 --modes none,regenerate      full run: no extra args (none, regenerate, fact_edit, renoise)
#       only the draft-revising methods, added to an existing folder:  --modes none,fact_edit,renoise
#   bash 11_eval_revision.sh --predictions FILE              score another model's predictions (e.g. AR GPT-2)
# SPLIT=rev_test runs the held-out test split (default rev_dev). Results go to
# $WORK/eval/revision/<split>/<checkpoint or predictions file name>/ unless OUT=... is set. A later run into the same
# folder computes only the methods each episode is missing; other decoding or edit settings need a new OUT.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
SPLIT="${SPLIT:-rev_dev}"
[ $# -ge 1 ] || { sed -n '2,8p' "$0"; exit 1; }

if [ "$1" = --predictions ]; then
  [ $# -ge 2 ] || { echo "--predictions needs a file"; exit 1; }
  PRED="$2"; shift 2
  NAME="$(basename "$PRED")"
  exec "$PYTHON" "$SCRIPTS_DIR/eval_revision.py" --llamafactory_dir "$LF_DIR" --dataset "$SPLIT" \
    --predictions "$PRED" --out_dir "${OUT:-$WORK/eval/revision/$SPLIT/${NAME%.*}}" "$@"
fi

CKPT="$1"; shift
"$PYTHON" "$SCRIPTS_DIR/eval_revision.py" --llamafactory_dir "$LF_DIR" --model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CKPT" --dataset "$SPLIT" --cutoff_len "$REV_CUTOFF_LEN" \
  --out_dir "${OUT:-$WORK/eval/revision/$SPLIT/$(basename "$CKPT")}" "$@"
