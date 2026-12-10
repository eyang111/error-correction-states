#!/usr/bin/env python
"""Checks to run before launching training.

1. Lengths: tokenizes every converted row exactly as ddm-sft does (DiffuLLaMA's MaskTokenWrapper tokenizer,
   which also splits digits) and fails if any  [bos] prompt [sep] answer [eos]  exceeds cutoff_len.
2. Decodes one of the longest training examples after DiffuLLaMA's preprocess_partical_dataset and checks
   that the initial box descriptions, the final query ("Box N") and the answer all survive. ddm-sft
   truncates the prompt from the LEFT, so a short cutoff_len silently deletes the initial state.
3. Loads the released DiffuGPT-m weights through the training code path and checks that every tensor was
   used (DiffuLLaMA loads them with strict=False, which would hide a name mismatch), then runs one
   diffusion decode end to end.
Exits non-zero if any check fails.
"""
import argparse
import os

import numpy as np

from boxes_common import (
    apply_attention_patch,
    build_batch,
    decode_answers,
    import_llamafactory,
    quiet_transformers,
    read_rows,
    resolve_dataset_file,
    to_partical_examples,
    verify_loaded,
)

FAILURES = []


def check(ok, msg):
    print(("  OK    " if ok else "  FAIL  ") + msg)
    if not ok:
        FAILURES.append(msg)


def token_lengths(rows, tokenizer, num_proc):
    """Prompt/answer token counts using the same tokenizer.encode call as preprocess_partical_dataset."""
    from datasets import Dataset

    def count(batch):
        return {
            "src": [len(tokenizer.encode(x, add_special_tokens=False)) for x in batch["instruction"]],
            "tgt": [len(tokenizer.encode(x, add_special_tokens=False)) for x in batch["output"]],
        }

    ds = Dataset.from_dict({"instruction": [r["instruction"] for r in rows], "output": [r["output"] for r in rows]})
    ds = ds.map(count, batched=True, num_proc=num_proc if len(rows) > 5000 else None,
                remove_columns=["instruction", "output"], desc="tokenizing")
    return np.array(ds["src"]), np.array(ds["tgt"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llamafactory_dir", required=True)
    ap.add_argument("--model_name_or_path", default="gpt2-medium")
    ap.add_argument("--checkpoint_dir", required=True, help="the released DiffuGPT-m weights")
    ap.add_argument("--cutoff_len", type=int, required=True)
    ap.add_argument("--datasets", default="boxes_train,boxes_dev,boxes_test")
    ap.add_argument("--num_proc", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--skip_model_check", action="store_true")
    args = ap.parse_args()

    import_llamafactory(args.llamafactory_dir)
    apply_attention_patch()
    from llamafactory.data.processors.supervised import preprocess_partical_dataset
    from llamafactory.hparams import get_infer_args
    from llamafactory.model import load_model, load_tokenizer

    model_args, data_args, finetuning_args, _ = get_infer_args(dict(
        model_name_or_path=args.model_name_or_path, checkpoint_dir=args.checkpoint_dir, stage="ddm-sft",
        finetuning_type="full", template="empty", cutoff_len=args.cutoff_len, shift=True,
        diffusion_steps=16, logits_temp=0.98,
    ))
    quiet_transformers()
    tokenizer = load_tokenizer(model_args)["tokenizer"]

    print("== Tokenizer ==")
    check(type(tokenizer).__name__ == "MaskTokenWrapper",
          f"DiffuLLaMA's GPT-2-medium tokenizer wrapper in use (model_name_or_path={args.model_name_or_path!r})")
    check(tokenizer.mask_token_id == len(tokenizer) - 1,
          f"[MASK] is the added token {tokenizer.mask_token_id} (vocab {len(tokenizer)})")
    print(f"        bos {tokenizer.bos_token_id}  sep {tokenizer.sep_token_id}  eos {tokenizer.eos_token_id}  "
          f"pad {tokenizer.pad_token_id}  mask {tokenizer.mask_token_id}")

    print(f"== Lengths of [bos] prompt [sep] answer [eos] (cutoff_len = {args.cutoff_len}) ==")
    longest, worst = None, 0
    for name in args.datasets.split(","):
        rows = read_rows(resolve_dataset_file(args.llamafactory_dir, name))
        src, tgt = token_lengths(rows, tokenizer, args.num_proc)
        total = src + tgt + 3
        over = int((total > args.cutoff_len).sum())
        print(f"  {name:<16} {len(rows):>6} rows   mean {total.mean():5.1f}   p99 {np.percentile(total, 99):4.0f}"
              f"   max {total.max():4d}   longer than cutoff_len: {over}")
        worst = max(worst, int(total.max()))
        if longest is None or name == "boxes_train":
            i = int(total.argmax())
            longest = (name, i, rows[i], int(total[i]))
    suggestion = int(np.ceil(worst / 8) * 8)
    check(worst <= args.cutoff_len,
          f"every example fits (longest {worst})" + ("" if worst <= args.cutoff_len else
                                                       f": set CUTOFF_LEN >= {suggestion}"))
    check(args.cutoff_len <= 1024, "cutoff_len <= 1024 (GPT-2 position embeddings)")

    name, idx, row, n = longest
    print(f"== Longest {name} example (row {idx}, {n} tokens) after ddm-sft preprocessing ==")
    feats = preprocess_partical_dataset(to_partical_examples([row]), tokenizer=tokenizer, data_args=data_args)
    ids, src_mask = feats["input_ids"][0], feats["src_mask"][0]
    s = sum(src_mask)  # [bos] + prompt + [sep]
    after = ids[s:]
    eos_at = after.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in after else None
    answer_ids = after if eos_at is None else after[:eos_at]
    n_pad = 0 if eos_at is None else len(after) - eos_at - 1

    def dec(t):
        return tokenizer.decode(t, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    prompt_text, answer_text = dec(ids[1:s - 1]), dec(answer_ids)
    print(f"  [bos] {prompt_text} [sep] {answer_text} [eos] + {n_pad} x [pad]   ({len(ids)} positions)")
    initial = row["instruction"].split(". ")[0] + "."
    query = row["instruction"].rsplit(". ", 1)[-1]
    check(ids[0] == tokenizer.bos_token_id and ids[s - 1] == tokenizer.sep_token_id,
          "starts with [bos]; prompt ends with [sep]")
    check(prompt_text.startswith(initial), f"initial box descriptions kept: '{initial[:70]}...'")
    check(prompt_text.endswith(". " + query), f"final query kept: '{query if len(query) < 60 else query[:57] + '...'}'")
    check(prompt_text == row["instruction"], "prompt decodes to the full instruction (nothing truncated)")
    check(eos_at is not None and answer_text == row["output"], f"answer kept, then [eos]: '{row['output']}'")

    if not args.skip_model_check:
        import torch
        from safetensors.torch import load_file

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"== Released DiffuGPT-m weights ({args.checkpoint_dir}) on {device} ==")
        model_args.compute_dtype = torch.float32
        model_args.device_map = {"": device}
        model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False)
        quiet_transformers()
        n_tensors = len(load_file(os.path.join(args.checkpoint_dir, "model.safetensors")))
        problems = verify_loaded(model, args.checkpoint_dir)
        check(not problems, f"all {n_tensors} checkpoint tensors loaded with identical values; lm_head tied to "
                            "embed_tokens" + "".join(f"\n        {p}" for p in problems))
        check(model.embed_tokens.weight.shape[0] == len(tokenizer),
              f"embedding rows ({model.embed_tokens.weight.shape[0]}) == vocab size incl. [MASK]")
        check(all(bool(block.attn.bias.all()) for block in model.denoise_model.h),
              "causal mask removed in every layer (bidirectional attention)")

        from llamafactory.train.ddm import trainer as ddm_trainer

        ddm_trainer.print = lambda *a, **k: None
        input_ids, src = build_batch([row], tokenizer, data_args)
        with torch.no_grad():
            x0 = ddm_trainer.generate_samples(model, finetuning_args, tokenizer,
                                              {"input_ids": input_ids, "src_mask": src}, eval=True, gsm=True)
        pred = decode_answers(x0, src, tokenizer)[0]
        check(True, f"one {finetuning_args.diffusion_steps}-step diffusion decode ran. Before fine-tuning DiffuGPT-m "
                    f"answers {pred[:60]!r} (gold {row['output']!r}); it is not expected to be right yet")

    if FAILURES:
        raise SystemExit(f"\n{len(FAILURES)} check(s) failed; fix them before training.")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
