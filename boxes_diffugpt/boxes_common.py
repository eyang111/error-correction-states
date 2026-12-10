"""Helpers shared by the Boxes x DiffuGPT scripts (preflight, training launcher, evaluation).

Everything here reuses DiffuLLaMA's own code (their LLaMA-Factory fork) so that tokenization,
sequence layout, model loading and decoding are identical between training and evaluation.
"""
import json
import os
import re
import sys

# The "contains ..." / "is empty" answers in the Boxes data.
EMPTY_ANSWER = "is empty"


def import_llamafactory(lf_dir):
    """Import llamafactory from DiffuLLaMA's fork, never from an upstream LLaMA-Factory install."""
    src = os.path.realpath(os.path.join(lf_dir, "src"))
    if not os.path.isdir(os.path.join(src, "llamafactory")):
        sys.exit(f"[boxes] {src} does not contain llamafactory/. Point LF_DIR at DiffuLLaMA/LLaMA-Factory.")
    if src not in sys.path:
        sys.path.insert(0, src)
    import llamafactory

    if not os.path.realpath(llamafactory.__file__).startswith(src + os.sep):
        sys.exit(
            f"[boxes] imported llamafactory from {llamafactory.__file__}, expected DiffuLLaMA's fork in {src}. "
            "Uninstall the other LLaMA-Factory or run inside the env set up by 0_setup.sh."
        )
    import importlib

    importlib.import_module("llamafactory.train.ddm.model")  # exists only in DiffuLLaMA's fork
    return llamafactory


def apply_attention_patch(quiet=True):
    """Apply DiffuLLaMA's 4D attention-mask patch to transformers' GPT2Model.forward.

    `llamafactory-cli` applies it only in its own process (cli.py). Under torchrun the workers run
    LLaMA-Factory's launcher.py, which never imports cli.py, and GPT-2 then crashes on the [B,1,L,L]
    mask DiffuGPT passes. Every entry point in this folder calls this function first.
    """
    from llamafactory import attention_patch

    if quiet:
        # The patched forward prints "logging....attention-mask for 4d" on every call; silence it.
        attention_patch.print = lambda *args, **kwargs: None
    attention_patch.replace_attention_mask()

    import transformers

    patched = transformers.models.gpt2.modeling_gpt2.GPT2Model.forward
    assert patched is attention_patch.forward_gpt2, "GPT-2 attention patch did not take effect"


def declare_tied_lm_head():
    """Let the Trainer save DiscreteDiffusionModel checkpoints as safetensors.

    lm_head shares its weight with embed_tokens, but DiscreteDiffusionModel does not declare that tie, so
    transformers 4.44 refuses to save it ("contained shared tensors {'lm_head.weight', 'embed_tokens.weight'}
    that are mismatching the transformers base configuration") and training dies at the first checkpoint.
    (The authors' DeepSpeed setup sidesteps this by cloning tensors before saving.) Declaring the tie makes
    save_pretrained drop lm_head.weight: the same 292-tensor layout as the released diffugpt-m
    checkpoint, which DiffuLLaMA's loader re-ties on load.
    """
    from llamafactory.train.ddm.model import DiscreteDiffusionModel

    DiscreteDiffusionModel._tied_weights_keys = ["lm_head.weight"]


def is_main_process():
    return int(os.environ.get("LOCAL_RANK", "0")) == 0 and int(os.environ.get("RANK", "0")) == 0


def load_dataset_info(lf_dir, dataset_dir="data"):
    path = os.path.join(lf_dir, dataset_dir, "dataset_info.json")
    with open(path, encoding="utf-8") as f:
        return path, json.load(f)


def resolve_dataset_file(lf_dir, name, dataset_dir="data"):
    """Path of a dataset registered in LLaMA-Factory/data/dataset_info.json (same rule LLaMA-Factory uses)."""
    info_path, info = load_dataset_info(lf_dir, dataset_dir)
    if name not in info:
        sys.exit(f"[boxes] dataset '{name}' is not registered in {info_path}. Run 1_convert.sh first.")
    return os.path.join(lf_dir, dataset_dir, info[name]["file_name"])


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_partical_examples(rows):
    """Rows -> the aligned format that LLaMA-Factory hands to preprocess_partical_dataset (ddm-sft)."""
    return {
        "prompt": [[{"role": "user", "content": r["instruction"]}] for r in rows],
        "response": [[{"role": "assistant", "content": r["output"]}] for r in rows],
    }


def verify_loaded(model, checkpoint_dir):
    """Problems (empty list if none) with how the weights in checkpoint_dir ended up in `model`.

    DiffuLLaMA's loader calls load_state_dict(strict=False), and if checkpoint_dir has no model.safetensors it
    loads nothing at all, leaving plain GPT-2 weights. Neither case raises, so check explicitly.
    """
    import torch
    from safetensors.torch import load_file

    path = os.path.join(checkpoint_dir, "model.safetensors")
    if not os.path.isfile(path):
        return [f"{path} not found (the loader would silently keep the base GPT-2 weights)"]
    ckpt = load_file(path)
    state = model.state_dict()
    problems = []
    unused = [k for k in ckpt if k not in state]
    if unused:
        problems.append(f"{len(unused)} of {len(ckpt)} checkpoint tensors match no parameter, e.g. {unused[:3]}")
    not_loaded = [k for k in state if k not in ckpt and k != "lm_head.weight"]  # lm_head is tied to embed_tokens
    if not_loaded:
        problems.append(f"{len(not_loaded)} parameters are not in the checkpoint, e.g. {not_loaded[:3]}")
    differ = [k for k in ckpt if k in state and not torch.equal(state[k].cpu(), ckpt[k].to(state[k].dtype))]
    if differ:
        problems.append(f"{len(differ)} parameters differ from the checkpoint, e.g. {differ[:3]}")
    if model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr():
        problems.append("lm_head is not tied to embed_tokens")
    return problems


def quiet_transformers():
    """LLaMA-Factory's argument parser turns transformers logging up to INFO; turn it back down."""
    import transformers

    transformers.utils.logging.set_verbosity_error()


def build_batch(rows, tokenizer, data_args):
    """Model inputs laid out exactly as in training: [bos] prompt [sep] answer [eos] [pad]... (cutoff_len).

    Uses DiffuLLaMA's own preprocess_partical_dataset. The answer positions are blanked to [pad] here; the
    sampler masks every non-prompt position anyway, so the gold answer can never reach the model.
    """
    import torch
    from llamafactory.data.processors.supervised import preprocess_partical_dataset

    feats = preprocess_partical_dataset(to_partical_examples(rows), tokenizer=tokenizer, data_args=data_args)
    input_ids = torch.tensor(feats["input_ids"], dtype=torch.long)
    src_mask = torch.tensor(feats["src_mask"], dtype=torch.long).bool()
    input_ids = input_ids.masked_fill(~src_mask, tokenizer.pad_token_id)
    return input_ids, src_mask


def decode_answers(x0, src_mask, tokenizer):
    """Answer text from generate_samples' output: the tokens after [sep], up to the first [eos] or [pad].

    With shift=True, generate_samples returns positions 1..L-1, so the first answer position S
    (S = number of prompt positions incl. [bos] and [sep]) is at index S-1.
    """
    stops = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    answers = []
    for row, s in zip(x0.tolist(), src_mask.sum(1).tolist()):
        toks = row[s - 1:]
        cut = next((i for i, t in enumerate(toks) if t in stops), len(toks))
        text = tokenizer.decode(toks[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answers.append(text.strip())
    return answers


# ----------------------------------------------------------------------------------------------
# Scoring (mirrors entity-tracking-lms/src/evaluation/compute_metrics.py for the non-zero-shot format:
# a prediction is correct if it equals the gold answer, or lists exactly the same set of objects).
# ----------------------------------------------------------------------------------------------
def normalize_answer(text):
    text = " ".join(text.replace("\t", " ").replace("\n", " ").split())
    return text.rstrip(" .")


def answer_items(answer):
    """'contains the a and the b' -> {'a', 'b'}; 'is empty' -> set(); anything else -> None."""
    answer = normalize_answer(answer)
    if answer == EMPTY_ANSWER:
        return frozenset()
    if answer.startswith("contains "):
        parts = re.split(r",? and |, ", answer[len("contains "):])
        return frozenset(p[4:] if p.startswith("the ") else p for p in parts)
    return None


def score(pred, gold):
    pred_n, gold_n = normalize_answer(pred), normalize_answer(gold)
    exact = pred_n == gold_n
    pred_items, gold_items = answer_items(pred_n), answer_items(gold_n)
    correct = exact or (pred_items is not None and pred_items == gold_items)
    return correct, exact


def parse_state(text, num_boxes=7):
    """'Box 0 contains the a and the b, Box 1 is empty, ...' -> {0: frozenset({'a', 'b'}), 1: frozenset(), ...}.

    None unless every box 0..num_boxes-1 is described exactly once in that format.
    """
    state = {}
    for part in re.split(r",\s*(?=Box \d)", normalize_answer(text)):
        m = re.fullmatch(r"Box (\d+) (contains .+|is empty)", part.strip())
        items = answer_items(m.group(2)) if m else None
        if items is None or int(m.group(1)) in state:
            return None
        state[int(m.group(1))] = items
    return state if sorted(state) == list(range(num_boxes)) else None


def load_generator(lf_dir, checkpoint_dir, cutoff_len, diffusion_steps=64, logits_temp=0.98, dtype="auto",
                   model_name_or_path="gpt2-medium"):
    """Load a checkpoint the way training does and return generate(rows) -> (answers, truncated flags).

    Rows need "instruction" and "output" (the output only sets the layout; it is blanked before decoding).
    Decoding is DiffuLLaMA's generate_samples in argmax mode, as in eval_boxes.py.
    """
    import torch

    import_llamafactory(lf_dir)
    apply_attention_patch()
    from llamafactory.hparams import get_infer_args
    from llamafactory.model import load_model, load_tokenizer
    from llamafactory.train.ddm import trainer as ddm_trainer

    ddm_trainer.print = lambda *a, **k: None  # generate_samples prints a banner per batch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":
        dtype = "fp32" if device == "cpu" else ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
    model_args, data_args, finetuning_args, _ = get_infer_args(dict(
        model_name_or_path=model_name_or_path, checkpoint_dir=checkpoint_dir, stage="ddm-sft",
        finetuning_type="full", template="empty", cutoff_len=cutoff_len, shift=True,
        diffusion_steps=diffusion_steps, logits_temp=logits_temp,
    ))
    quiet_transformers()
    model_args.compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    model_args.device_map = {"": device}
    tokenizer = load_tokenizer(model_args)["tokenizer"]
    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False)
    quiet_transformers()
    problems = verify_loaded(model, checkpoint_dir)
    if problems:
        sys.exit("Checkpoint did not load cleanly:\n  " + "\n  ".join(problems))
    print(f"[boxes] loaded {checkpoint_dir} on {device} ({dtype})", flush=True)

    def generate(rows):
        input_ids, src_mask = build_batch(rows, tokenizer, data_args)
        with torch.no_grad():
            x0 = ddm_trainer.generate_samples(model, finetuning_args, tokenizer,
                                              {"input_ids": input_ids, "src_mask": src_mask}, eval=True, gsm=True)
        answers = decode_answers(x0.cpu(), src_mask, tokenizer)
        kept = src_mask.sum(1).tolist()
        truncated = [k != len(tokenizer.encode(r["instruction"], add_special_tokens=False)) + 2
                     for k, r in zip(kept, rows)]
        return answers, truncated

    return generate
