#!/usr/bin/env bash
# Revision experiment, autoregressive side (ar_revision.py: the AR correction baseline's training and decoding).
#   bash 12_ar_revision.sh train        GPT-2 on rev_train       -> $WORK/outputs/gpt2-m-revision
#   bash 12_ar_revision.sh train_fact   GPT-2 on rev_train_fact  -> $WORK/outputs/gpt2-m-revision-fact (upper bound)
#   bash 12_ar_revision.sh decode       draft, forced, filter@1/2/4/8 and (once train_fact is done) fact_in_prompt
#                                       on SPLIT, then scored exactly like DiffuGPT (eval_revision.py)
# Both trainings start from AR_CKPT (default $HOME/entity-tracking-lms/outputs/gpt2-medium/best) and run EPOCHS
# epochs (default 3, the same as 10_train_revision.sh). SPLIT=rev_test for the test split (default rev_dev).
# Results go to $WORK/eval/revision/<split>/gpt2-m-revision/ unless OUT=... is set; extra arguments go to
# ar_revision.py (e.g. decode --limit 300).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
AR_CKPT="${AR_CKPT:-$HOME/entity-tracking-lms/outputs/gpt2-medium/best}"
AR_OUT="${AR_OUT:-$WORK/outputs/gpt2-m-revision}"
SPLIT="${SPLIT:-rev_dev}"
DATA="$LF_DIR/data/boxes_revision"
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 1; }
ACTION="$1"; shift

case "$ACTION" in
  train|train_fact)
    if [ "$ACTION" = train ]; then FILE=rev_train.json; DEST="$AR_OUT"; else FILE=rev_train_fact.json; DEST="$AR_OUT-fact"; fi
    "$PYTHON" "$SCRIPTS_DIR/ar_revision.py" train --checkpoint "$AR_CKPT" --data "$DATA/$FILE" --out "$DEST" \
      --epochs "${EPOCHS:-3}" --cutoff "$REV_CUTOFF_LEN" "$@"
    echo "Next: bash 12_ar_revision.sh decode" ;;
  decode)
    OUT="${OUT:-$WORK/eval/revision/$SPLIT/$(basename "$AR_OUT")}"
    FACT=()
    if [ -f "$AR_OUT-fact/config.json" ]; then FACT=(--fact_checkpoint "$AR_OUT-fact")
    else echo "No $AR_OUT-fact yet: skipping fact_in_prompt (bash 12_ar_revision.sh train_fact)"; fi
    "$PYTHON" "$SCRIPTS_DIR/ar_revision.py" decode --checkpoint "$AR_OUT" ${FACT[@]+"${FACT[@]}"} \
      --data "$DATA/$SPLIT.json" --out "$OUT" "$@"
    "$PYTHON" "$SCRIPTS_DIR/eval_revision.py" --llamafactory_dir "$LF_DIR" --dataset "$SPLIT" \
      --predictions "$OUT/predictions.jsonl" --out_dir "$OUT" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
