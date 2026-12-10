"""
Generate predictions with a (fine-tuned) GPT-2 model on a boxes split and score
them with the repo's official metric code (src/evaluation/compute_metrics.py).

Writes:
  <output_dir>/<prefix>test_predictions.tsv   same format as model-outputs/*/t5/test_predictions.tsv
  <output_dir>/<prefix>metrics.json           overall + per-numops accuracy

Example:
    python src/gpt2/evaluate_gpt2.py \
        --model_path outputs/gpt2_boxes_nso_exp2_max3/best \
        --test_file  data/boxes-dataset-v1/t5_boxes_nso_exp2_max3/test-t5.jsonl \
        --output_dir outputs/gpt2_boxes_nso_exp2_max3

Use --model_path gpt2 to evaluate the non-finetuned model.
"""

import argparse
import json
import os
import sys

import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boxes_data import load_examples  # noqa: E402
from common import evaluation_module, generate_predictions, get_device  # noqa: E402


def write_tsv(path, examples, preds):
    df = pd.DataFrame({
        "target": [ex.eval_target for ex in examples],
        "prediction": preds,
        "input": [ex.eval_input for ex in examples],
    })
    df.to_csv(path, sep="\t", index=True)


def summarize(res_ex, res_states):
    out = {
        "example_accuracy": float(res_ex["correct"].mean()),
        "num_examples": int(len(res_ex)),
        "state_accuracy": float(res_states["correct"].mean()) if len(res_states) else None,
        "num_states": int(len(res_states)),
        "mean_precision": float(res_ex["precision"].mean()),
        "mean_recall": float(res_ex["recall"].mean()),
    }
    by_numops = res_ex.groupby("numops_local")["correct"].agg(["mean", "count"])
    out["accuracy_by_numops"] = {int(k): {"accuracy": float(r["mean"]), "count": int(r["count"])}
                                 for k, r in by_numops.iterrows()}
    # breakdowns used in the paper: boxes whose state equals the initial description vs not
    for col in ["eq_initial", "is_empty", "involves_move_content"]:
        g = res_ex.groupby(col)["correct"].agg(["mean", "count"])
        out[f"accuracy_by_{col}"] = {int(k): {"accuracy": float(r["mean"]), "count": int(r["count"])}
                                     for k, r in g.iterrows()}
    return out


def main():
    p = argparse.ArgumentParser("Evaluate GPT-2 on the boxes data.")
    p.add_argument("--model_path", required=True)
    p.add_argument("--test_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--prefix", default="", help="Filename prefix, e.g. 'disjoint-vocab_'.")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=40)
    p.add_argument("--limit", type=int, default=None,
                   help="Evaluate only the first N examples (keep a multiple of 7 "
                        "so state accuracy groups stay aligned).")
    p.add_argument("--device", default="auto")
    p.add_argument("--predictions_only", action="store_true",
                   help="Skip generation and only score an existing TSV.")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tsv_path = os.path.join(args.output_dir, f"{args.prefix}test_predictions.tsv")

    examples = load_examples(args.test_file, limit=args.limit)
    if not args.predictions_only:
        device = get_device(args.device)
        print(f"device: {device}; examples: {len(examples)}")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_path).to(device)
        preds = generate_predictions(model, tokenizer, examples, device,
                                     batch_size=args.batch_size,
                                     max_new_tokens=args.max_new_tokens)
        write_tsv(tsv_path, examples, preds)
        print(f"wrote {tsv_path}")

    gold_path = args.test_file
    if args.limit is not None:
        # compute_metrics reads gold lines in lockstep with the TSV
        gold_path = os.path.join(args.output_dir, f"{args.prefix}gold_subset.jsonl")
        with open(args.test_file, encoding="utf-8") as fin, open(gold_path, "w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                if i >= args.limit:
                    break
                fout.write(line)

    cm = evaluation_module()
    res_ex, res_states = cm.compute_metrics(tsv_path, gold_file_path=gold_path)
    metrics = summarize(res_ex, res_states)
    metrics.update({"model_path": args.model_path, "test_file": args.test_file})
    with open(os.path.join(args.output_dir, f"{args.prefix}metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("#" * 80)
    print(f"Example accuracy: {metrics['example_accuracy']:.4f} ({metrics['num_examples']} examples)")
    print(f"State accuracy:   {metrics['state_accuracy']:.4f} ({metrics['num_states']} states)")
    print("Accuracy by number of operations affecting the queried box:")
    for k, v in metrics["accuracy_by_numops"].items():
        print(f"  {k}: {v['accuracy']:.4f}  (n={v['count']})")
    print("#" * 80)


if __name__ == "__main__":
    main()
