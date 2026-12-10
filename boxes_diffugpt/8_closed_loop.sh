#!/usr/bin/env bash
# Closed loop: feed the model's own state back in at every step (see closed_loop.py).
#   bash 8_closed_loop.sh <checkpoint_dir> <direct|tracker> [closed_loop.py args, e.g. --corrupt_share 0.25]
#   bash 8_closed_loop.sh rule      (no model, no GPU)
#   add --inject_after_step 3 to plant one error in every trajectory after step 3 (own results folder, "-inject3")
# SPLIT=boxes_corr_test runs the test split (default boxes_corr_dev). Results go to
# $WORK/eval/closed_loop/<split>/<checkpoint>-<mode>/ unless OUT=... is set; use a new OUT for other settings.
# The per-step teacher-forced comparison is read from the matching 6_eval_correction.sh results folder if it exists.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
SPLIT="${SPLIT:-boxes_corr_dev}"

TAG="" PREV=""
for arg in "$@"; do
  [ "$PREV" = --inject_after_step ] && TAG="-inject$arg"
  case "$arg" in --inject_after_step=*) TAG="-inject${arg#*=}" ;; esac
  PREV="$arg"
done

if [ "${1:-}" = rule ]; then
  shift
  exec "$PYTHON" "$SCRIPTS_DIR/closed_loop.py" --llamafactory_dir "$LF_DIR" --dataset "$SPLIT" --mode rule \
    --out_dir "${OUT:-$WORK/eval/closed_loop/$SPLIT/rule$TAG}" "$@"
fi
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 1; }
CKPT="$1"; MODE="$2"; shift 2
case "$MODE" in
  tracker) CUT="$CUTOFF_LEN" ;;
  direct) CUT="$CORR_CUTOFF_LEN" ;;
  *) echo "mode must be direct, tracker or rule"; exit 1 ;;
esac

"$PYTHON" "$SCRIPTS_DIR/closed_loop.py" --llamafactory_dir "$LF_DIR" --model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CKPT" --dataset "$SPLIT" --mode "$MODE" --cutoff_len "$CUT" \
  --teacher_forced_dir "$WORK/eval/correction/$SPLIT/$(basename "$CKPT")-$MODE" \
  --out_dir "${OUT:-$WORK/eval/closed_loop/$SPLIT/$(basename "$CKPT")-$MODE$TAG}" "$@"
