"""Fine-tune and evaluate a clean GPT-2 tracker on the existing Boxes correction splits."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "boxes_diffugpt"))
from boxes_common import parse_state, read_rows
from eval_correction import judge, parse_direct, queries_for, summarize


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
    settings = TrainingArguments(
        output_dir=str(destination), num_train_epochs=1, learning_rate=1e-4,
        lr_scheduler_type="cosine", warmup_steps=100, weight_decay=0.0,
        per_device_train_batch_size=16, gradient_accumulation_steps=8,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        save_strategy="no", logging_steps=10, report_to=[], seed=42,
    )
    trainer = Trainer(model=model, args=settings, train_dataset=examples, data_collator=collate)
    trainer.train()
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)


def decode(model, tokenizer, queries, batch_size, max_new_tokens, raw_file):
    import torch

    model.eval()
    tokenizer.padding_side = "left"
    predictions = {}
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        inputs = tokenizer([q["instruction"] for q in batch], return_tensors="pt",
                           padding=True, add_special_tokens=False).to(model.device)
        width = inputs.input_ids.shape[1]
        if width + max_new_tokens > model.config.max_position_embeddings:
            raise ValueError("Prompt and generation budget exceed the GPT-2 context length")
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     num_beams=1, eos_token_id=tokenizer.eos_token_id,
                                     pad_token_id=tokenizer.pad_token_id)
        answers = tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
        for query, answer in zip(batch, answers):
            record = {"qid": query["qid"], "pred": answer.strip()}
            predictions[query["qid"]] = record
            raw_file.write(json.dumps(record) + "\n")
    return predictions


def score_predictions(rows, predictions, mode):
    # These are the same judge and summary functions used by the DiffuGPT run.
    first_true = next(row for row in rows if row["label"] == "CORRECT")
    written = mode == "tracker" or parse_direct(first_true["output"], 7)[1] is not None
    judged = judge(rows, predictions, mode, 7)
    records, metrics = summarize(rows, judged, 7, written)
    if mode == "direct" and written:
        derived = []
        for row, (_, state) in zip(rows, judged):
            agrees = state is not None and state == parse_state(row["candidate"], 7)
            derived.append(("CORRECT" if agrees else "INCORRECT", state))
        _, derived_metrics = summarize(rows, derived, 7, written=True)
        keys = ("detection_accuracy", "flags_corrupted (recall)", "accepts_true (specificity)",
                "precision", "f1")
        metrics["verdict_from_written_state"] = {k: derived_metrics[k] for k in keys}
    return records, metrics


def evaluate(args, model, tokenizer, rows, destination):
    import torch

    model.to("cuda" if torch.cuda.is_available() else "cpu")
    queries = queries_for(rows, args.mode, 7)
    with (destination / "raw_predictions.jsonl").open("w") as raw:
        predictions = decode(model, tokenizer, queries, args.batch_size, args.max_new_tokens, raw)
    records, metrics = score_predictions(rows, predictions, args.mode)
    with (destination / "predictions.jsonl").open("w") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for key in ("examples", "detection_accuracy", "repair_exact", "adopted_state_accuracy"):
        print(f"{key} = {metrics[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--cutoff", type=int, default=320)
    ev = sub.add_parser("eval")
    ev.add_argument("--mode", choices=["tracker", "direct"], required=True)
    ev.add_argument("--batch-size", type=int, default=32)
    ev.add_argument("--max-new-tokens", type=int, default=160)
    for cmd in (fit, ev):
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--data", type=Path, required=True, help="corr_train/dev/test.json")
        cmd.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}. Choose a fresh directory.")
    if not (args.checkpoint / "config.json").is_file():
        parser.error(f"Expected a local Hugging Face checkpoint in {args.checkpoint}")
    rows = read_rows(args.data)
    if not rows:
        parser.error(f"Empty correction split: {args.data}")
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        destination = Path(tmp) / "result"
        destination.mkdir()
        if args.command == "train":
            train(args, model, tokenizer, rows, destination)
        else:
            evaluate(args, model, tokenizer, rows, destination)
        (destination / "run_args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
        os.rename(destination, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
