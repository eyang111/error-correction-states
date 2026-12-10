#!/usr/bin/env python
"""Queried-box accuracy of a fine-tuned DiffuGPT checkpoint on a converted Boxes split.

Decoding is DiffuLLaMA's own sampler, llamafactory.train.ddm.trainer.generate_samples, in the argmax mode the
authors use for GSM8K: every non-prompt position starts as [MASK] and is filled in over `diffusion_steps` steps,
committing the most confident positions first. Inputs come from the same preprocess_partical_dataset as training
([bos] prompt [sep] ... padded to cutoff_len, which must equal the training value). The answer is the text after
[sep] up to the first [eos]/[pad]. Scoring follows Kim & Schuster's compute_metrics.py: correct if the answer
equals the gold one or names exactly the same set of objects.

One process:           eval_boxes.py --checkpoint_dir CKPT --dataset boxes_dev_select --cutoff_len 256 --out_dir OUT
One process per GPU:   add --num_shards N --shard_id i, then run once more with --num_shards N --summarize
(eval_checkpoint.sh does this.) Interrupted runs resume: rows already in the shard files are skipped.

Writes to --out_dir: predictions.jsonl, metrics.json, and compute_metrics/{preds.tsv,gold.jsonl}, which the
Boxes authors' script reads:  python entity-tracking-lms/src/evaluation/compute_metrics.py \
                                  --model_output OUT/compute_metrics/preds.tsv --gold_data OUT/compute_metrics/gold.jsonl
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

from boxes_common import (
    EMPTY_ANSWER,
    apply_attention_patch,
    build_batch,
    decode_answers,
    import_llamafactory,
    quiet_transformers,
    read_rows,
    resolve_dataset_file,
    score,
    verify_loaded,
)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llamafactory_dir", required=True)
    ap.add_argument("--dataset", required=True, help="registered name, e.g. boxes_dev_select or boxes_test")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--checkpoint_dir", help="fine-tuned checkpoint (contains model.safetensors)")
    ap.add_argument("--model_name_or_path", default="gpt2-medium")
    ap.add_argument("--cutoff_len", type=int, help="must equal the training cutoff_len")
    ap.add_argument("--diffusion_steps", type=int, default=64, help="authors' GSM8K setting: 64")
    ap.add_argument("--logits_temp", type=float, default=0.98, help="authors' GSM8K setting: 0.98")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (quick checks)")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--summarize", action="store_true", help="merge shard files and write metrics only")
    return ap.parse_args()


def shard_path(out_dir, shard_id, num_shards):
    return os.path.join(out_dir, f"predictions.shard{shard_id}of{num_shards}.jsonl")


def write_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_records(path):
    """Prediction records in a shard file. A record cut off by an interrupted run is dropped (and redone)."""
    records, intact = [], True
    with open(path) as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                intact = False
    if not intact:
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
    return records


def run_shard(args, rows):
    import torch

    import_llamafactory(args.llamafactory_dir)
    apply_attention_patch()
    from llamafactory.hparams import get_infer_args
    from llamafactory.model import load_model, load_tokenizer
    from llamafactory.train.ddm import trainer as ddm_trainer

    ddm_trainer.print = lambda *a, **k: None  # generate_samples prints a banner per batch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    config = {
        "checkpoint_dir": os.path.abspath(args.checkpoint_dir),
        "dataset": args.dataset,
        "rows": len(rows),
        "model_name_or_path": args.model_name_or_path,
        "cutoff_len": args.cutoff_len,
        "diffusion_steps": args.diffusion_steps,
        "logits_temp": args.logits_temp,
        "dtype": str(dtype).replace("torch.", ""),
        "sampler": "llamafactory.train.ddm.trainer.generate_samples (argmax, top-k confidence unmasking)",
    }
    config_path = os.path.join(args.out_dir, "eval_config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            previous = json.load(f)
        if previous != config:
            sys.exit(f"{args.out_dir} holds results for a different setup:\n{previous}\nUse another --out_dir.")
    else:
        write_json(config_path, config)

    path = shard_path(args.out_dir, args.shard_id, args.num_shards)
    mine = list(range(args.shard_id, len(rows), args.num_shards))
    done = {r["idx"] for r in read_records(path)} if os.path.exists(path) else set()
    todo = [i for i in mine if i not in done]
    print(f"[shard {args.shard_id}/{args.num_shards}] {len(mine)} rows, {len(done)} already done, "
          f"{len(todo)} to decode on {device} ({config['dtype']})", flush=True)
    if not todo:
        return

    model_args, data_args, finetuning_args, _ = get_infer_args(dict(
        model_name_or_path=args.model_name_or_path, checkpoint_dir=args.checkpoint_dir, stage="ddm-sft",
        finetuning_type="full", template="empty", cutoff_len=args.cutoff_len, shift=True,
        diffusion_steps=args.diffusion_steps, logits_temp=args.logits_temp,
    ))
    quiet_transformers()
    model_args.compute_dtype = dtype
    model_args.device_map = {"": device}
    tokenizer = load_tokenizer(model_args)["tokenizer"]
    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False)
    quiet_transformers()
    problems = verify_loaded(model, args.checkpoint_dir)
    if problems:
        sys.exit("Checkpoint did not load cleanly:\n  " + "\n  ".join(problems))

    n_correct = n_seen = n_truncated = 0
    start = time.time()
    with open(path, "a") as out:
        for b in range(0, len(todo), args.batch_size):
            idxs = todo[b:b + args.batch_size]
            batch = [rows[i] for i in idxs]
            input_ids, src_mask = build_batch(batch, tokenizer, data_args)
            with torch.no_grad():
                x0 = ddm_trainer.generate_samples(model, finetuning_args, tokenizer,
                                                  {"input_ids": input_ids, "src_mask": src_mask}, eval=True, gsm=True)
            preds = decode_answers(x0.cpu(), src_mask, tokenizer)
            for i, row, pred, kept in zip(idxs, batch, preds, src_mask.sum(1).tolist()):
                truncated = kept != len(tokenizer.encode(row["instruction"], add_special_tokens=False)) + 2
                correct, exact = score(pred, row["output"])
                out.write(json.dumps({"idx": i, "sample_id": row["sample_id"], "numops": row["numops"],
                                      "gold": row["output"], "pred": pred, "correct": correct, "exact": exact,
                                      "truncated": truncated}) + "\n")
                n_correct += correct
                n_truncated += truncated
            out.flush()
            n_seen += len(batch)
            rate = n_seen / (time.time() - start)
            print(f"[shard {args.shard_id}] {n_seen}/{len(todo)}  acc {n_correct / n_seen:.4f}  "
                  f"{rate:.1f} rows/s  eta {(len(todo) - n_seen) / rate / 60:.1f} min", flush=True)
    if n_truncated:
        print(f"WARNING: {n_truncated} prompts were truncated at cutoff_len={args.cutoff_len}", flush=True)


def summarize(args, rows):
    records = {}
    for path in glob.glob(os.path.join(args.out_dir, f"predictions.shard*of{args.num_shards}.jsonl")):
        records.update((r["idx"], r) for r in read_records(path))
    missing = len(rows) - sum(i in records for i in range(len(rows)))
    if missing:
        sys.exit(f"{missing} of {len(rows)} rows have no prediction yet; run the remaining shards first.")
    recs = [records[i] for i in range(len(rows))]
    with open(os.path.join(args.out_dir, "eval_config.json")) as f:
        config = json.load(f)

    def acc(rs):
        return {"n": len(rs), "accuracy": sum(r["correct"] for r in rs) / len(rs)} if rs else {"n": 0}

    by_numops = defaultdict(list)
    for r in recs:
        by_numops[r["numops"]].append(r)
    # Rows come in groups of 7 (Box 0-6 after the same operations); a state is right if all 7 are.
    states = [recs[i:i + 7] for i in range(0, len(recs) - len(recs) % 7, 7)]
    metrics = {
        **config,
        "n": len(recs),
        "accuracy": sum(r["correct"] for r in recs) / len(recs),
        "exact_match": sum(r["exact"] for r in recs) / len(recs),
        "state_accuracy": sum(all(r["correct"] for r in s) for s in states) / max(1, len(states)),
        "by_numops": {str(k): acc(v) for k, v in sorted(by_numops.items())},
        "by_answer": {
            "is empty": acc([r for r in recs if r["gold"] == EMPTY_ANSWER]),
            "contains": acc([r for r in recs if r["gold"] != EMPTY_ANSWER]),
        },
        "truncated_prompts": sum(r["truncated"] for r in recs),
    }
    write_json(os.path.join(args.out_dir, "metrics.json"), metrics)
    with open(os.path.join(args.out_dir, "predictions.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    # Files for entity-tracking-lms/src/evaluation/compute_metrics.py (same row order as the gold file).
    cm_dir = os.path.join(args.out_dir, "compute_metrics")
    os.makedirs(cm_dir, exist_ok=True)
    with open(os.path.join(cm_dir, "preds.tsv"), "w") as tsv, open(os.path.join(cm_dir, "gold.jsonl"), "w") as gold:
        tsv.write("\ttarget\tprediction\tinput\n")
        for i, (row, r) in enumerate(zip(rows, recs)):
            pred = " ".join(r["pred"].split())
            tsv.write(f"{i}\t{row['output']}\t{pred}\t{row['instruction']} .\n")
            gold.write(json.dumps({"sentence": f"{row['instruction']} {row['output']}.", "numops": row["numops"]}) + "\n")

    print(f"\n{args.dataset} | {len(recs)} rows | {config['diffusion_steps']} diffusion steps | {config['checkpoint_dir']}")
    print(f"  accuracy {metrics['accuracy']:.4f}   exact match {metrics['exact_match']:.4f}   "
          f"all 7 boxes of a state right {metrics['state_accuracy']:.4f}")
    print(f"  gold 'is empty' {metrics['by_answer']['is empty'].get('accuracy', float('nan')):.4f}   "
          f"gold 'contains ...' {metrics['by_answer']['contains'].get('accuracy', float('nan')):.4f}")
    print("  by numops (operations that changed the queried box):")
    print("    numops       n   accuracy")
    for k, v in metrics["by_numops"].items():
        print(f"    {k:>6}  {v['n']:>6}   {v['accuracy']:.4f}")
    if metrics["truncated_prompts"]:
        print(f"  WARNING: {metrics['truncated_prompts']} prompts were truncated (cutoff_len too small)")
    print(f"  -> {os.path.join(args.out_dir, 'metrics.json')}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = read_rows(resolve_dataset_file(args.llamafactory_dir, args.dataset))
    if args.limit:
        rows = rows[:args.limit]
    if not args.summarize:
        if not args.checkpoint_dir or not args.cutoff_len:
            sys.exit("--checkpoint_dir and --cutoff_len are required")
        run_shard(args, rows)
    if args.summarize or args.num_shards == 1:
        summarize(args, rows)


if __name__ == "__main__":
    main()
