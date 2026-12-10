#!/usr/bin/env python
"""List a run's checkpoints, or pick the one with the best dev accuracy (used by 4_select_and_test.sh).

    select_checkpoint.py list OUTPUT_DIR              -> "name<TAB>path" per checkpoint, in training order
    select_checkpoint.py best OUTPUT_DIR DEV_EVAL_DIR -> "name<TAB>path" of the best one; table on stderr
Best = highest dev accuracy, then exact match, then the later checkpoint. The dev diffusion loss logged
during training is shown for reference only.
"""
import glob
import json
import os
import re
import sys


def candidates(output_dir):
    found = []
    for path in glob.glob(os.path.join(output_dir, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(path))
        if m and os.path.isfile(os.path.join(path, "model.safetensors")):
            found.append((int(m.group(1)), "checkpoint-" + m.group(1), path))
    found.sort()
    if os.path.isfile(os.path.join(output_dir, "model.safetensors")):  # saved at the very end of training
        state = os.path.join(output_dir, "trainer_state.json")
        step = json.load(open(state))["global_step"] if os.path.isfile(state) else float("inf")
        if step not in {s for s, _, _ in found}:  # otherwise identical to the last checkpoint
            found.append((step, "final", output_dir))
    return found


def dev_loss(output_dir, step):
    state = os.path.join(output_dir, "trainer_state.json")
    if not os.path.isfile(state):
        return None
    for entry in json.load(open(state)).get("log_history", []):
        if entry.get("step") == step and "eval_loss" in entry:
            return entry["eval_loss"]
    return None


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "list":
        for _, name, path in candidates(sys.argv[2]):
            print(f"{name}\t{path}")
        return
    if len(sys.argv) != 4 or sys.argv[1] != "best":
        sys.exit(__doc__)
    output_dir, dev_dir = sys.argv[2], sys.argv[3]
    table = []
    for step, name, path in candidates(output_dir):
        metrics_path = os.path.join(dev_dir, name, "metrics.json")
        if os.path.isfile(metrics_path):
            m = json.load(open(metrics_path))
            table.append({"name": name, "path": path, "step": step, "accuracy": m["accuracy"],
                          "exact_match": m["exact_match"], "dev_loss": dev_loss(output_dir, step), "n": m["n"]})
    if not table:
        sys.exit(f"No dev results in {dev_dir}")
    best = max(table, key=lambda r: (r["accuracy"], r["exact_match"], r["step"]))

    print(f"\nDev accuracy per checkpoint ({table[0]['n']} rows):", file=sys.stderr)
    print("  checkpoint          accuracy  exact   dev diffusion loss", file=sys.stderr)
    for r in table:
        loss = f"{r['dev_loss']:.4f}" if r["dev_loss"] is not None else "-"
        mark = "  <- selected" if r is best else ""
        print(f"  {r['name']:<18}  {r['accuracy']:.4f}    {r['exact_match']:.4f}  {loss:>8}{mark}", file=sys.stderr)
    with open(os.path.join(dev_dir, "selection.json"), "w") as f:
        json.dump({"selected": best, "candidates": table}, f, indent=2)
    print(f"{best['name']}\t{best['path']}")


if __name__ == "__main__":
    main()
