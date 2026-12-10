#!/usr/bin/env bash
# Correction experiment, steps 2 and 4: score a checkpoint on a correction split, teacher-forced.
#   bash 6_eval_correction.sh <checkpoint_dir> <tracker|direct> [eval_correction.py args, e.g. --diffusion_steps 128]
#   bash 6_eval_correction.sh rule      (no model, no GPU: the untouched-box rule baseline)
# tracker  the checkpoint tracks the state in the clean Boxes format (one query per box, CUTOFF_LEN); the
#          meaningful before-fine-tuning score for the clean checkpoint (step 2)
# direct   the checkpoint reads the correction prompt and writes CORRECT / INCORRECT. <state> (CORR_CUTOFF_LEN);
#          for the correction-fine-tuned checkpoint (step 4)
# SPLIT=boxes_corr_test scores the held-out test split (default boxes_corr_dev). Results go to
# $WORK/eval/correction/<split>/<checkpoint>-<mode>/ unless OUT=... is set; use a new OUT for other decoding settings.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
SPLIT="${SPLIT:-boxes_corr_dev}"
if [ "${1:-}" = rule ]; then
  shift
  exec "$PYTHON" "$SCRIPTS_DIR/eval_correction.py" --llamafactory_dir "$LF_DIR" --dataset "$SPLIT" \
    --mode untouched_rule --out_dir "${OUT:-$WORK/eval/correction/$SPLIT/untouched-rule}" "$@"
fi
[ $# -ge 2 ] || { sed -n '2,11p' "$0"; exit 1; }
CKPT="$1"; MODE="$2"; shift 2
case "$MODE" in
  tracker) CUT="$CUTOFF_LEN" ;;
  direct) CUT="$CORR_CUTOFF_LEN" ;;
  *) echo "mode must be tracker or direct"; exit 1 ;;
esac

"$PYTHON" "$SCRIPTS_DIR/eval_correction.py" --llamafactory_dir "$LF_DIR" --model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CKPT" --dataset "$SPLIT" --mode "$MODE" --cutoff_len "$CUT" \
  --out_dir "${OUT:-$WORK/eval/correction/$SPLIT/$(basename "$CKPT")-$MODE}" "$@"
