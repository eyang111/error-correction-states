#!/usr/bin/env python
"""Autoregressive GPT-2 for the revision experiment: train on trajectories, then draft -> late fact -> revise.

Training and decoding are those of the AR correction baseline (ar_correction.py): the text is
instruction + " " + output + <eos> with the loss on the answer only; Hugging Face Trainer with learning rate 1e-4,
cosine schedule, 100 warmup steps, global batch 128 (16 per GPU x accumulation), bf16, seed 42, final model saved;
greedy decoding with left padding that stops at <eos>. Changes for this experiment: --epochs (3, the same as the
DiffuGPT revision run), cutoff 480 (the longest GPT-2 sequence is 408 tokens), and room for a whole trajectory
(262 GPT-2 tokens including <eos>).

  train   fine-tune --checkpoint on rev_train.json (or on rev_train_fact.json for the fact-in-prompt upper bound)
  decode  for every episode of rev_dev.json or rev_test.json, write predictions.jsonl for eval_revision.py:
            none            the greedy draft, written without the fact
            forced          a draft that already agrees with the fact is kept. Otherwise: the draft's own tokens up to
                            the fact's box, then the fact, then greedy decoding again. AR's natural revision: states
                            before the fact cannot change
            filter@N        the draft is the first candidate; while nothing agrees with the fact, sample up to N more
                            trajectories without it (temperature 1, no top-k or top-p) and keep the first that agrees;
                            if none does, use forced. One set of samples serves every N in --filter_n (default
                            1,2,4,8), so accuracy can be read as N grows
            fact_in_prompt  greedy decoding from instruction_with_fact with the model trained on rev_train_fact
                            (--fact_checkpoint; skipped without it): the upper bound
          "passes" counts the trajectories each method generated after the draft (0 when the draft already agrees;
          filter@N: samples drawn, plus 1 if it fell back to forced).
"""
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE / "boxes_diffugpt"):  # next to boxes_common.py, or one level up like ar_correction.py
    if (folder / "boxes_common.py").is_file():
        sys.path.insert(0, str(folder))
        break
from boxes_common import read_rows  # noqa: E402
from eval_revision import BOX_RE, EMPTY, parse_trajectory  # noqa: E402

STATE_HEAD = re.compile(r"State \d+:")


# ------------------------------------------------------------------------------------------------- training
def encode_pairs(rows, tokenizer, cutoff):
    examples = []
    for row in rows:
        prompt_ids = tokenizer.encode(row["instruction"], add_special_tokens=False)
        answer_ids = tokenizer.encode(" " + row["output"], add_special_tokens=False)
        answer_ids.append(tokenizer.eos_token_id)
        ids = prompt_ids + answer_ids
        if len(ids) > cutoff:
            raise ValueError(f"Training sequence has {len(ids)} tokens, exceeding cutoff {cutoff}")
        examples.append({"input_ids": ids, "labels": [-100] * len(prompt_ids) + answer_ids})
    return examples


def train(args, model, tokenizer, rows, destination):
    import torch
    from transformers import Trainer, TrainingArguments

    def collate(batch):
        width = max(len(item["input_ids"]) for item in batch)
        inputs, masks, labels = [], [], []
        for item in batch:
            length = len(item["input_ids"])
            pad = width - length
            inputs.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
            masks.append([1] * length + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {"input_ids": torch.tensor(inputs), "attention_mask": torch.tensor(masks),
                "labels": torch.tensor(labels)}

    examples = encode_pairs(rows, tokenizer, args.cutoff)
    n_gpus = max(1, torch.cuda.device_count())  # one process: Trainer spreads each batch over every visible GPU
    if args.global_batch % (args.per_device_batch * n_gpus):
        sys.exit(f"Global batch {args.global_batch} does not split into {args.per_device_batch} per GPU x {n_gpus} GPUs")
    accumulation = args.global_batch // (args.per_device_batch * n_gpus)
    print(f"{len(examples)} examples, {args.epochs:g} epochs; batch {args.per_device_batch} per GPU x {accumulation} "
          f"accumulation x {n_gpus} GPU(s) = {args.global_batch}", flush=True)
    settings = TrainingArguments(
        output_dir=str(destination), num_train_epochs=args.epochs, learning_rate=1e-4,
        lr_scheduler_type="cosine", warmup_steps=100, weight_decay=0.0,
        per_device_train_batch_size=args.per_device_batch, gradient_accumulation_steps=accumulation,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        save_strategy="no", logging_steps=10, report_to=[], seed=42,
    )
    trainer = Trainer(model=model, args=settings, train_dataset=examples, data_collator=collate)
    trainer.train()
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)


# ------------------------------------------------------------------------------------------------- decoding
def load(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return model, tokenizer


def generate(model, tokenizer, prompts, max_new_tokens, sample=False):
    """Continuations of token-id prompts, left-padded as in ar_correction.py, each cut at its first <eos>."""
    import torch

    width = max(len(p) for p in prompts)
    if width + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt and generation budget exceed the GPT-2 context length")
    pad, eos = tokenizer.pad_token_id, tokenizer.eos_token_id
    input_ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=model.device)
    attention_mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    how = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0) if sample else dict(do_sample=False, num_beams=1)
    with torch.inference_mode():
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                             eos_token_id=eos, pad_token_id=pad, **how)
    return [row[:row.index(eos)] if eos in row else row for row in out[:, width:].tolist()]


def text(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


def fact_cut(tokenizer, ids, row):
    """How many draft tokens come before ' Box {fact_box}:' of 'State {fact_step}:' (None if the draft lacks it).

    The cut is made in the generated tokens themselves, so the forced prefix is exactly what the model wrote."""
    pieces = [tokenizer.decode([t], clean_up_tokenization_spaces=False) for t in ids]
    joined = "".join(pieces)
    state = re.search(rf"State {row['fact_step']}:", joined)
    if not state:
        return None
    following = STATE_HEAD.search(joined, state.end())
    at = joined.find(f" Box {row['fact_box']}:", state.end(), following.start() if following else len(joined))
    position = 0
    for i, piece in enumerate(pieces):
        if position == at:
            return i
        position += len(piece)
    return None


def fact_objects(row):
    return frozenset(x for x in BOX_RE.search(row["fact_slots"]).group(2).split() if x != EMPTY)


def agrees(trajectory, row):
    return parse_trajectory(trajectory).get(row["fact_step"], {}).get(row["fact_box"]) == fact_objects(row)


def revise(args, model, tokenizer, rows):
    """Draft, forced and filter@N for one batch of episodes, with the model trained without facts."""
    prompts = [tokenizer.encode(r["instruction"], add_special_tokens=False) for r in rows]
    drafts = generate(model, tokenizer, prompts, args.max_new_tokens)
    draft_texts = [text(tokenizer, d) for d in drafts]
    consistent = [agrees(t, r) for t, r in zip(draft_texts, rows)]  # the fact agrees with the plan: keep the plan

    cuts = [None if consistent[b] else fact_cut(tokenizer, drafts[b], rows[b]) for b in range(len(rows))]
    heads = {b: drafts[b][:c] + tokenizer.encode(rows[b]["fact_slots"], add_special_tokens=False)
             for b, c in enumerate(cuts) if c is not None}
    forced = list(draft_texts)  # consistent drafts, and drafts without the fact's box, stay as they are
    if heads:
        todo = sorted(heads)
        budget = max(1, args.max_new_tokens - min(len(heads[b]) for b in todo))
        for b, tail in zip(todo, generate(model, tokenizer, [prompts[b] + heads[b] for b in todo], budget)):
            forced[b] = text(tokenizer, heads[b] + tail)

    # the greedy draft is the first candidate (0 samples); the others are drawn only while nothing agrees
    first = [0 if consistent[b] else None for b in range(len(rows))]
    kept = [draft_texts[b] if consistent[b] else None for b in range(len(rows))]
    for n in range(1, max(args.filter_n) + 1):
        todo = [b for b in range(len(rows)) if first[b] is None]
        if not todo:
            break
        for b, ids in zip(todo, generate(model, tokenizer, [prompts[b] for b in todo], args.max_new_tokens,
                                         sample=True)):
            sample = text(tokenizer, ids)
            if agrees(sample, rows[b]):
                first[b], kept[b] = n, sample

    out = []
    for b, row in enumerate(rows):
        revised = {"none": draft_texts[b], "forced": forced[b]}
        passes = {"none": 0, "forced": 0 if consistent[b] else 1}
        for n in args.filter_n:
            hit = first[b] is not None and first[b] <= n
            revised[f"filter@{n}"] = kept[b] if hit else forced[b]
            passes[f"filter@{n}"] = first[b] if hit else n + 1
        out.append({"episode_id": row["episode_id"], "draft": draft_texts[b], "revised": revised, "passes": passes,
                    "draft_agrees_with_fact": consistent[b], "forced_fallback": not consistent[b] and cuts[b] is None,
                    "filter_first_match": first[b]})
    return out


def decode(args, rows, destination):
    import torch

    model, tokenizer = load(args.checkpoint)
    predictions = []
    for i in range(0, len(rows), args.batch_size):
        predictions += revise(args, model, tokenizer, rows[i:i + args.batch_size])
        print(f"[ar-revision] draft, forced, filter: {len(predictions)}/{len(rows)} episodes", flush=True)
    if args.fact_checkpoint:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model, tokenizer = load(args.fact_checkpoint)
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            prompts = [tokenizer.encode(r["instruction_with_fact"], add_special_tokens=False) for r in batch]
            for p, ids in zip(predictions[i:i + len(batch)], generate(model, tokenizer, prompts, args.max_new_tokens)):
                p["revised"]["fact_in_prompt"] = text(tokenizer, ids)
                p["passes"]["fact_in_prompt"] = 1
            print(f"[ar-revision] fact_in_prompt: {min(i + len(batch), len(rows))}/{len(rows)} episodes", flush=True)
    with (destination / "predictions.jsonl").open("w") as f:
        for p in predictions:
            f.write(json.dumps(p) + "\n")

    n = len(predictions)
    print(f"the draft already agreed with the fact in {sum(p['draft_agrees_with_fact'] for p in predictions)}/{n} "
          "episodes (kept as it is by forced and filter)")
    print(f"forced: the draft had no fact box to cut at in {sum(p['forced_fallback'] for p in predictions)}/{n} "
          "episodes (kept unchanged)")
    for k in args.filter_n:
        hits = sum(p["filter_first_match"] is not None and p["filter_first_match"] <= k for p in predictions)
        print(f"filter@{k}: the draft or one of {k} samples agreed with the fact in {hits}/{n} episodes "
              f"({hits / n:.1%}); the rest use forced")


# ------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--epochs", type=float, default=3, help="the DiffuGPT revision run uses 3")
    fit.add_argument("--cutoff", type=int, default=480)
    fit.add_argument("--global_batch", type=int, default=128)
    fit.add_argument("--per_device_batch", type=int, default=16)
    dec = sub.add_parser("decode")
    dec.add_argument("--fact_checkpoint", type=Path, help="the model trained on rev_train_fact (fact_in_prompt)")
    dec.add_argument("--filter_n", default="1,2,4,8", help="sample budgets to report for filter")
    dec.add_argument("--batch_size", type=int, default=32)
    dec.add_argument("--max_new_tokens", type=int, default=300, help="a trajectory is 262 GPT-2 tokens with <eos>")
    dec.add_argument("--limit", type=int, default=None, help="only the first N episodes")
    for cmd in (fit, dec):
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--data", type=Path, required=True,
                         help="train: rev_train.json or rev_train_fact.json; decode: rev_dev.json or rev_test.json")
        cmd.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}. Choose a fresh directory.")
    for ckpt in (args.checkpoint, getattr(args, "fact_checkpoint", None)):
        if ckpt is not None and not (ckpt / "config.json").is_file():
            parser.error(f"Expected a local Hugging Face checkpoint in {ckpt}")
    rows = read_rows(args.data)
    if not rows:
        parser.error(f"Empty split: {args.data}")
    if args.command == "decode":
        if "fact_slots" not in rows[0]:
            parser.error(f"{args.data} has no facts: decode needs rev_dev.json or rev_test.json")
        args.filter_n = sorted({int(x) for x in args.filter_n.split(",") if x.strip()})
        rows = rows[:args.limit]
    from transformers import set_seed

    set_seed(42)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        destination = Path(tmp) / "result"
        destination.mkdir()
        if args.command == "train":
            model, tokenizer = load(args.checkpoint)
            train(args, model, tokenizer, rows, destination)
        else:
            decode(args, rows, destination)
        (destination / "run_args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
        os.rename(destination, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
