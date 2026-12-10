#!/usr/bin/env python
"""Convert the Boxes dataset (Kim & Schuster, ACL 2023) to DiffuLLaMA's LLaMA-Factory format and
register it in LLaMA-Factory/data/dataset_info.json.

Input: {train,dev,test}-t5.jsonl of t5_boxes_nso_exp2_max3 (the Base split). Each row has
  sentence         the completed final statement. It contains the answer, so it is never model input.
  sentence_masked  "<initial boxes>. <operations>. Box 2 <extra_id_0> ."
  masked_content   "<extra_id_0> contains the key"  or  "<extra_id_0> is empty"
  numops           how many operations changed the queried box
The <extra_id_0> sentinel is T5 formatting; DiffuGPT's ddm-sft does its own masking, so it is stripped:
  instruction = sentence_masked up to <extra_id_0>, trimmed       -> "... Box 2"
  output      = masked_content minus the leading <extra_id_0>      -> "contains the key"
Every row is checked to satisfy  f"{instruction} {output}." == sentence.

Files written to LLaMA-Factory/data/boxes/ and registered as:
  boxes_train       all 90,090 training rows
  boxes_dev         all 20,020 dev rows
  boxes_test        all 90,090 test rows (held out until the end)
  boxes_dev_loss    1,024 random dev rows: diffusion loss logged during training
  boxes_dev_select  every row of 30 random dev samples (2,730 rows, all 13 states x 7 boxes each):
                    checkpoint selection by decoded accuracy
numops and sample_id are kept in each row for evaluation; LLaMA-Factory ignores extra columns.
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import Counter

MARKER = "<extra_id_0>"
FINAL_QUERY = re.compile(r"(?:^|\. )Box \d+$")  # the prompt must end with the queried box


def convert_row(row, where):
    masked, content, sentence = row["sentence_masked"], row["masked_content"], row["sentence"]
    if masked.count(MARKER) != 1 or not content.startswith(MARKER):
        raise ValueError(f"{where}: unexpected T5 formatting: ...{masked[-40:]!r} / {content!r}")
    instruction, tail = masked.split(MARKER, 1)
    instruction = instruction.strip()
    output = content[len(MARKER):].strip()
    if tail.strip() != ".":
        raise ValueError(f"{where}: text after {MARKER} is {tail!r}, expected ' .'")
    if f"{instruction} {output}." != sentence:
        raise ValueError(f"{where}: instruction + output does not rebuild `sentence`")
    if not FINAL_QUERY.search(instruction):
        raise ValueError(f"{where}: prompt does not end with the queried box: ...{instruction[-40:]!r}")
    if output != "is empty" and not output.startswith("contains the "):
        raise ValueError(f"{where}: unexpected answer {output!r}")
    return {
        "instruction": instruction,
        "output": output,
        "numops": int(row["numops"]),
        "sample_id": int(row["sample_id"]),
    }


def read_split(boxes_dir, split):
    path = os.path.join(boxes_dir, f"{split}-t5.jsonl")
    with open(path, encoding="utf-8") as f:
        return [convert_row(json.loads(line), f"{path}:{i + 1}") for i, line in enumerate(f)]


def write_rows(path, rows):
    # A JSON list with one row per line: valid for LLaMA-Factory and still greppable.
    with open(path, "w", encoding="utf-8") as f:
        f.write("[\n")
        f.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        f.write("\n]\n")


def git_exclude(path):
    """Add `path` to the enclosing clone's .git/info/exclude so the derived data cannot be committed."""
    repo = os.path.realpath(path)
    while repo != os.path.dirname(repo) and not os.path.isdir(os.path.join(repo, ".git")):
        repo = os.path.dirname(repo)
    if not os.path.isdir(os.path.join(repo, ".git")):
        return
    pattern = "/" + os.path.relpath(os.path.realpath(path), repo).replace(os.sep, "/") + "/"
    exclude = os.path.join(repo, ".git", "info", "exclude")
    os.makedirs(os.path.dirname(exclude), exist_ok=True)
    existing = open(exclude).read().split("\n") if os.path.exists(exclude) else []
    if pattern not in existing:
        with open(exclude, "a") as f:
            f.write(f"\n# Boxes data must not be committed (dataset authors' request)\n{pattern}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes_dir", required=True, help=".../boxes-dataset-v1/t5_boxes_nso_exp2_max3")
    ap.add_argument("--llamafactory_dir", required=True, help=".../DiffuLLaMA/LLaMA-Factory")
    ap.add_argument("--subdir", default="boxes", help="folder under LLaMA-Factory/data/ for the converted files")
    ap.add_argument("--dev_loss_rows", type=int, default=1024)
    ap.add_argument("--dev_select_samples", type=int, default=30, help="220 = the whole dev split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = os.path.join(args.llamafactory_dir, "data")
    info_path = os.path.join(data_dir, "dataset_info.json")
    if not os.path.isfile(info_path):
        sys.exit(f"{info_path} not found; is --llamafactory_dir DiffuLLaMA/LLaMA-Factory?")

    splits = {split: read_split(args.boxes_dir, split) for split in ("train", "dev", "test")}

    # Kim & Schuster assign initial world states to splits disjointly, so no prompt should repeat across splits.
    train_prompts = {r["instruction"] for r in splits["train"]}
    for split in ("dev", "test"):
        overlap = sum(r["instruction"] in train_prompts for r in splits[split])
        if overlap:
            sys.exit(f"{overlap} {split} prompts also occur in train; refusing to continue.")

    rng = random.Random(args.seed)
    dev = splits["dev"]
    dev_loss = rng.sample(dev, min(args.dev_loss_rows, len(dev)))
    dev_ids = sorted({r["sample_id"] for r in dev})
    chosen = set(random.Random(args.seed).sample(dev_ids, min(args.dev_select_samples, len(dev_ids))))
    dev_select = [r for r in dev if r["sample_id"] in chosen]  # original order: 7 boxes of a state stay together

    outputs = {
        "train": splits["train"],
        "dev": dev,
        "test": splits["test"],
        "dev_loss": dev_loss,
        "dev_select": dev_select,
    }
    out_dir = os.path.join(data_dir, args.subdir)
    os.makedirs(out_dir, exist_ok=True)
    git_exclude(out_dir)

    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    backup = os.path.join(out_dir, "dataset_info.json.orig")  # inside the git-excluded folder
    if not os.path.exists(backup):
        shutil.copyfile(info_path, backup)
    for name, rows in outputs.items():
        file_name = f"{args.subdir}/boxes_{name}.json"
        write_rows(os.path.join(data_dir, file_name), rows)
        info[f"boxes_{name}"] = {"file_name": file_name, "columns": {"prompt": "instruction", "response": "output"}}
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Registered in {info_path} (original saved as {backup}):")
    for name, rows in outputs.items():
        empty = sum(r["output"] == "is empty" for r in rows)
        print(f"  boxes_{name:<11} {len(rows):>6} rows   'is empty' answers: {empty / len(rows):.1%}")
    numops = Counter(r["numops"] for r in splits["test"])
    print("Test rows by numops (operations that changed the queried box):",
          ", ".join(f"{k}:{numops[k]}" for k in sorted(numops)))
    ex = next(r for r in splits["train"] if r["numops"] == 2 and r["output"] != "is empty")
    print("\nExample training row:")
    print(f"  instruction: {ex['instruction']}")
    print(f"  output:      {ex['output']}")
    print(f"  numops:      {ex['numops']}")


if __name__ == "__main__":
    main()
