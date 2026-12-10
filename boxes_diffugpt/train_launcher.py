#!/usr/bin/env python
"""Start DiffuLLaMA's LLaMA-Factory training (stage ddm-sft) with two fixes applied in this process.

1. Attention patch. `llamafactory-cli train` applies DiffuLLaMA's GPT-2 attention patch only in the CLI
   process. With more than one GPU (or FORCE_TORCHRUN=1) it relaunches LLaMA-Factory's launcher.py under
   torchrun, and those worker processes never import cli.py. Unpatched GPT-2 then fails on the first step
   with "The size of tensor a (L) must match the size of tensor b (L*L)": DiffuGPT passes a [B,1,L,L] mask.
2. Checkpoint saving. Without DeepSpeed, transformers 4.44 refuses to save the tied lm_head/embed_tokens
   weights as safetensors, so training dies at the first checkpoint (see boxes_common.declare_tied_lm_head).
Otherwise this file does exactly what launcher.py does: run_exp on a YAML config.

    python train_launcher.py config.yaml                                     # 1 GPU
    python -m torch.distributed.run --nproc_per_node 4 train_launcher.py config.yaml
Run it from DiffuLLaMA/LLaMA-Factory (dataset_dir "data" is relative), as 3_train.sh does.
"""
import os
import sys

from boxes_common import apply_attention_patch, declare_tied_lm_head, import_llamafactory, is_main_process


def main():
    if len(sys.argv) != 2 or not sys.argv[1].endswith((".yaml", ".yml")):
        sys.exit("usage: train_launcher.py config.yaml")
    import_llamafactory(os.environ.get("LF_DIR", os.getcwd()))
    apply_attention_patch()
    declare_tied_lm_head()
    if is_main_process():
        print("[boxes] applied DiffuGPT 4D attention-mask patch and tied-lm_head saving fix", flush=True)

    from llamafactory.train.tuner import run_exp

    run_exp()  # reads sys.argv[1], exactly like `llamafactory-cli train config.yaml`


if __name__ == "__main__":
    main()
