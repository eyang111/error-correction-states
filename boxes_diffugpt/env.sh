# shellcheck shell=bash
# Shared settings, sourced by every numbered script. Override anything by exporting it first, e.g.
#   WORK=/scratch/$USER/boxes bash 0_setup.sh
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export WORK="${WORK:-$SCRIPTS_DIR/work}"                                 # clones, data, weights, outputs
export DIFFULLAMA_DIR="${DIFFULLAMA_DIR:-$WORK/DiffuLLaMA}"              # github.com/HKUNLP/DiffuLLaMA
export LF_DIR="${LF_DIR:-$DIFFULLAMA_DIR/LLaMA-Factory}"                  # their LLaMA-Factory fork (stage ddm-sft)
export BOXES_REPO_DIR="${BOXES_REPO_DIR:-$WORK/entity-tracking-lms}"     # github.com/sebschu/entity-tracking-lms
export BOXES_RAW_DIR="${BOXES_RAW_DIR:-$WORK/boxes-dataset-v1/t5_boxes_nso_exp2_max3}"  # Base split, unzipped
export DIFFUGPT_DIR="${DIFFUGPT_DIR:-$WORK/models/diffugpt-m}"           # huggingface.co/diffusionfamily/diffugpt-m

# AR base model: only its config/tokenizer/architecture are used; the weights are replaced by DiffuGPT-m.
# Keep "medium" in the name: DiffuLLaMA's tokenizer loader adds the [MASK] token only when it sees "medium".
export BASE_MODEL="${BASE_MODEL:-gpt2-medium}"

# Sequence length for [bos] prompt [sep] answer [eos] [pad...]. Measured with DiffuLLaMA's tokenizer, the
# longest Boxes example is 239 tokens (train 238, dev 229, test 239), so the authors' own value, 256, fits
# everything. ddm-sft cuts prompts from the LEFT: a smaller value silently deletes the initial box descriptions
# (2_preflight.sh checks this).
export CUTOFF_LEN="${CUTOFF_LEN:-256}"

# Error-correction experiment (5_, 6_, 7_ scripts): the clean Boxes checkpoint to start from, and the length for
# "[bos] previous state, action, candidate [sep] verdict + repaired state [eos]" (longest example: 290 tokens).
export CLEAN_CKPT="${CLEAN_CKPT:-$WORK/baselines/diffugpt-m-clean-epoch1}"
export CORR_CUTOFF_LEN="${CORR_CUTOFF_LEN:-320}"

# Revision experiment (9_, 10_, 11_ scripts): "[bos] uncertain start + commands [sep] State 0 ... State 4 [eos]"
# with a fixed-length 300-token trajectory; the longest example is 471 tokens (rev_train_fact, the prompt with the fact).
export REV_CUTOFF_LEN="${REV_CUTOFF_LEN:-480}"

export RUN_NAME="${RUN_NAME:-diffugpt-m-boxes}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WORK/outputs/$RUN_NAME}"
export EVAL_DIR="${EVAL_DIR:-$WORK/eval/$RUN_NAME}"
export PYTHON="${PYTHON:-python}"

# Xet transfers fail behind some proxies; plain HTTPS downloads work everywhere.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
