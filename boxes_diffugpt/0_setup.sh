#!/usr/bin/env bash
# One-time setup on the GPU machine. Run it inside the Python environment you will train in.
# Recommended:  conda create -n diffugpt python=3.11 -y && conda activate diffugpt
# (The DiffuLLaMA authors used Python 3.11, torch 2.1.1, transformers 4.44.2.)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$WORK"

echo "== [1/4] Code =="
clone() {  # clone <url> <dir>
  if [ -d "$2/.git" ]; then echo "already cloned: $2"; else git clone --depth 1 "$1" "$2"; fi
}
clone https://github.com/HKUNLP/DiffuLLaMA.git "$DIFFULLAMA_DIR"
clone https://github.com/sebschu/entity-tracking-lms.git "$BOXES_REPO_DIR"

echo "== [2/4] Python packages =="
"$PYTHON" - <<'EOF'
import sys
if not ((3, 9) <= sys.version_info[:2] <= (3, 12)):
    sys.exit("Use Python 3.9-3.12 (3.11 recommended). DiffuLLaMA pins numpy<2 and transformers 4.44.2, "
             "which have no wheels for Python %d.%d." % sys.version_info[:2])
EOF
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  # Only installed when missing, so an existing CUDA build of torch is never replaced.
  "$PYTHON" -m pip install "${TORCH_SPEC:-torch==2.4.1}"
fi
# The authors' pins, plus fixes for installing them today: the newest pyarrow needs numpy>=2 (DiffuLLaMA
# pins numpy<2), pandas 3 breaks the Boxes authors' compute_metrics.py, and trl 0.9.6 imports rich without
# always getting it as a dependency.
"$PYTHON" -m pip install -q -r "$LF_DIR/requirements.txt" "pyarrow>=15,<18" "pandas>=2.0.0,<3" rich
"$PYTHON" -m pip install -q -e "${LF_DIR}[torch,metrics]"
"$PYTHON" - <<EOF
import sys
sys.path.insert(0, "$SCRIPTS_DIR")
from boxes_common import import_llamafactory
import_llamafactory("$LF_DIR")
import numpy, pyarrow, torch, transformers
print(f"torch {torch.__version__} | transformers {transformers.__version__} | numpy {numpy.__version__} | pyarrow {pyarrow.__version__}")
if torch.cuda.is_available():
    print(f"CUDA GPUs: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)} | bf16: {torch.cuda.is_bf16_supported()}")
else:
    print("WARNING: torch does not see a GPU. Install a CUDA build of torch before training.")
EOF

echo "== [3/4] Weights =="
"$PYTHON" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("diffusionfamily/diffugpt-m", local_dir="$DIFFUGPT_DIR")
# Training builds the model skeleton from $BASE_MODEL before loading DiffuGPT-m; cache it now.
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("$BASE_MODEL")
AutoModelForCausalLM.from_pretrained("$BASE_MODEL")
print("DiffuGPT-m in $DIFFUGPT_DIR; $BASE_MODEL cached.")
EOF

echo "== [4/4] Boxes data (Base split) =="
# The dataset authors ship it password-protected and ask that the unzipped files never go into a
# repository. It is unzipped into \$WORK, outside both clones; work/ is git-ignored.
if [ -f "$BOXES_RAW_DIR/train-t5.jsonl" ]; then
  echo "already unzipped: $BOXES_RAW_DIR"
else
  ZIP="$BOXES_REPO_DIR/data/boxes-dataset-v1.zip"
  if command -v unzip >/dev/null; then
    unzip -q -o -P iamnotaLM "$ZIP" 'boxes-dataset-v1/t5_boxes_nso_exp2_max3/*' -d "$WORK"
  else
    echo "unzip not found; using Python's zipfile (slower)."
    "$PYTHON" - "$ZIP" "$WORK" <<'EOF'
import sys, zipfile
prefix = "boxes-dataset-v1/t5_boxes_nso_exp2_max3/"
with zipfile.ZipFile(sys.argv[1]) as z:
    for name in z.namelist():
        if name.startswith(prefix):
            z.extract(name, sys.argv[2], pwd=b"iamnotaLM")
EOF
  fi
  [ "$BOXES_RAW_DIR" = "$WORK/boxes-dataset-v1/t5_boxes_nso_exp2_max3" ] || \
    echo "NOTE: unzipped to $WORK/boxes-dataset-v1, but BOXES_RAW_DIR=$BOXES_RAW_DIR"
fi
wc -l "$BOXES_RAW_DIR"/{train,dev,test}-t5.jsonl

echo "Setup done. Next: bash 1_convert.sh"
