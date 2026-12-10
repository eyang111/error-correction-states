#!/usr/bin/env python
"""Score a DiffuGPT checkpoint on the Boxes error-correction data (make_correction_data.py), teacher-forced.

Every example gives the TRUE previous state, the action and a candidate next state, so nothing the model predicts
is ever fed forward and every step is scored on its own. The gold answer is "Yes. <true next state>" if the
candidate is the true next state, else "No. <true next state>" (or CORRECT / INCORRECT. <state> in the short format).

--mode direct   The model reads the correction prompt and writes its verdict and the state (Yes/No. <state>).
                Use this for a model fine-tuned on the correction data (step 4).
--mode untouched_rule  No model: flags a candidate if a box the action does not name differs from the previous
                state, and repairs by copying those boxes back. A floor for detection; it cannot catch or fix
                errors confined to the boxes the action changes.
--mode tracker  The model is used as the plain Boxes tracker it was trained to be. For each step it answers
                "<previous state> <action> Box k" for all 7 boxes; the candidate counts as CORRECT if it equals
                that predicted state, and the predicted state is the repair. This is the meaningful
                before-fine-tuning score for the clean checkpoint (step 2), which has never seen the
                CORRECT/INCORRECT format and scores ~0 in direct mode for that reason alone.

Metrics (metrics.json, printed at the end):
  detection: accuracy; share of corrupted candidates flagged (recall); share of true candidates accepted
             (specificity); precision and F1 with INCORRECT as the positive class; unparsable outputs
  repair (corrupted candidates): the output names the true next state exactly; share of boxes right
  adopted state: the state you would keep (the candidate if CORRECT, the repair if INCORRECT) is the true next
             state; one number for detection and repair together, over all examples
  written state (full answer format and tracker mode): the state the model writes is the true next state, and
             whether its verdict agrees with it (Yes exactly when that state equals the candidate); per error
             kind and location, how often that state is right and how often it just repeats the candidate; and
             detection with the verdict read off the written state instead of the verdict token
  broken down by error kind, by action type, and by where the error is: only in boxes the action changed,
  only in boxes it left untouched, or both (a move error can hit one of each).
Predictions are appended to raw_predictions.jsonl as they are made, so an interrupted run resumes.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

from boxes_common import answer_items, load_generator, parse_state, read_rows, resolve_dataset_file
from eval_boxes import read_records, write_json

# Full format: "Yes. <state>" / "No. <state>". Short format (first experiment): "CORRECT" / "INCORRECT. <state>".
VERDICT_WORDS = {"Yes": "CORRECT", "No": "INCORRECT", "CORRECT": "CORRECT", "INCORRECT": "INCORRECT"}
VERDICT_RE = re.compile(r"(Yes|No|CORRECT|INCORRECT)\b[.:]?\s*(.*)")


def queries_for(rows, mode, num_boxes):
    """The inputs to decode: one per example (direct) or one per box of every distinct step (tracker)."""
    if mode == "direct":
        return [{"qid": i, "instruction": r["instruction"], "output": r["output"]} for i, r in enumerate(rows)]
    queries, seen = [], set()
    for r in rows:
        step = (r["sample_id"], r["step"])
        if step in seen:
            continue
        seen.add(step)
        truth = parse_state(r["next_state"], num_boxes)
        for k in range(num_boxes):
            gold = f"contains {' and '.join(f'the {o}' for o in sorted(truth[k]))}" if truth[k] else "is empty"
            queries.append({"qid": f"{step[0]}-{step[1]}-{k}", "instruction": f"{r['prev_state']} {r['action']} Box {k}",
                            "output": gold})
    return queries


def parse_direct(text, num_boxes):
    """(CORRECT / INCORRECT / None, the state written after the verdict or None) for either answer format."""
    m = VERDICT_RE.fullmatch(" ".join(text.split()))
    if not m:
        return None, None
    return VERDICT_WORDS[m.group(1)], (parse_state(m.group(2), num_boxes) if m.group(2) else None)


def judge(rows, preds, mode, num_boxes):
    """(verdict, repaired state) per example."""
    out = []
    for i, r in enumerate(rows):
        if mode == "direct":
            out.append(parse_direct(preds[i]["pred"], num_boxes))
            continue
        boxes = [answer_items(preds[f"{r['sample_id']}-{r['step']}-{k}"]["pred"]) for k in range(num_boxes)]
        tracked = None if any(b is None for b in boxes) else dict(enumerate(boxes))
        cand = parse_state(r["candidate"], num_boxes)
        out.append(("CORRECT" if tracked == cand else "INCORRECT", tracked))
    return out


def rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


LOCATIONS = ("action boxes only", "untouched boxes only", "both")


def error_location(r, num_boxes):
    """Where the candidate is wrong, relative to the boxes the action changed (None for a true candidate)."""
    prev, truth, cand = (parse_state(r[k], num_boxes) for k in ("prev_state", "next_state", "candidate"))
    wrong = {k for k in truth if cand[k] != truth[k]}
    touched = {k for k in truth if prev[k] != truth[k]}
    if not wrong:
        return None
    return LOCATIONS[0] if wrong <= touched else LOCATIONS[1] if not wrong & touched else LOCATIONS[2]


def judge_untouched_rule(rows, num_boxes):
    """No model: INCORRECT iff a box the action does not name differs from the previous state.

    The repair copies those boxes back from the previous state and keeps the named boxes as proposed, so it can
    only fix errors in untouched boxes. Uses the action text, not the true next state.
    """
    out = []
    for r in rows:
        prev, cand = parse_state(r["prev_state"], num_boxes), parse_state(r["candidate"], num_boxes)
        named = {int(b) for b in re.findall(r"Box (\d+)", r["action"])}
        if any(cand[k] != prev[k] for k in prev if k not in named):
            out.append(("INCORRECT", {k: cand[k] if k in named else prev[k] for k in prev}))
        else:
            out.append(("CORRECT", None))
    return out


def summarize(rows, judged, num_boxes, written=False):
    """written: every answer includes a state (full format, or tracker mode), so it can be scored on its own."""
    recs = []
    for r, (verdict, state) in zip(rows, judged):
        truth, cand = parse_state(r["next_state"], num_boxes), parse_state(r["candidate"], num_boxes)
        adopted = cand if verdict == "CORRECT" else state if verdict == "INCORRECT" else None
        rec = {"sample_id": r["sample_id"], "step": r["step"], "label": r["label"], "error_kind": r["error_kind"],
               "action_type": r["action_type"], "error_location": error_location(r, num_boxes),
               "verdict": verdict, "verdict_ok": verdict == r["label"], "adopted_ok": adopted == truth}
        if r["label"] == "INCORRECT":
            repaired = verdict == "INCORRECT" and state is not None
            rec["repair_exact"] = repaired and state == truth
            rec["repair_box_accuracy"] = sum(state[k] == truth[k] for k in truth) / num_boxes if repaired else 0.0
        if written:
            rec["state_ok"] = state == truth
            rec["wrote_candidate"] = state == cand
            rec["state_readable"] = state is not None
            rec["consistent"] = (None if state is None or verdict is None
                                 else (verdict == "CORRECT") == (state == cand))
        recs.append(rec)

    clean = [r for r in recs if r["label"] == "CORRECT"]
    corrupt = [r for r in recs if r["label"] == "INCORRECT"]
    tp = sum(r["verdict"] == "INCORRECT" for r in corrupt)
    fp = sum(r["verdict"] == "INCORRECT" for r in clean)
    recall, precision = rate(r["verdict"] == "INCORRECT" for r in corrupt), (tp / (tp + fp) if tp + fp else None)

    def corrupt_block(rs):
        block = {"n": len(rs), "flagged": rate(r["verdict"] == "INCORRECT" for r in rs),
                 "repaired_exactly": rate(r["repair_exact"] for r in rs)}
        if written:
            block["state_right"] = rate(r["state_ok"] for r in rs)
            block["wrote_candidate"] = rate(r["wrote_candidate"] for r in rs)
        return block

    by_kind, by_action = defaultdict(list), defaultdict(list)
    for r in recs:
        by_action[r["action_type"]].append(r)
        if r["label"] == "INCORRECT":
            by_kind[r["error_kind"]].append(r)
    extra = {}
    if written:
        extra = {
            "written_state_accuracy": rate(r["state_ok"] for r in recs),
            "written_state_unreadable": rate(not r["state_readable"] for r in recs),
            "verdict_agrees_with_written_state": rate(r["consistent"] for r in recs if r["consistent"] is not None),
        }
    return recs, {**extra,
        "examples": len(recs), "true_candidates": len(clean), "corrupted_candidates": len(corrupt),
        "detection_accuracy": rate(r["verdict_ok"] for r in recs),
        "flags_corrupted (recall)": recall,
        "accepts_true (specificity)": rate(r["verdict"] == "CORRECT" for r in clean),
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision and recall else 0.0,
        "unparsable": rate(r["verdict"] is None for r in recs),
        "repair_exact": rate(r["repair_exact"] for r in corrupt),
        "repair_exact_when_flagged": (sum(r["repair_exact"] for r in corrupt) / tp) if tp else None,
        "repair_box_accuracy": rate(r["repair_box_accuracy"] for r in corrupt),
        "adopted_state_accuracy": rate(r["adopted_ok"] for r in recs),
        "by_error_kind": {k: corrupt_block(v) for k, v in sorted(by_kind.items())},
        "by_error_location": {loc: corrupt_block([r for r in corrupt if r["error_location"] == loc])
                              for loc in LOCATIONS},
        "by_action": {k: {"n": len(v), "detection_accuracy": rate(r["verdict_ok"] for r in v),
                          "adopted_state_accuracy": rate(r["adopted_ok"] for r in v)}
                      for k, v in sorted(by_action.items())},
    }


def fmt(x):
    return "  -   " if x is None else f"{x:.4f}"


def report(m, config):
    how = (f"{config['diffusion_steps']} diffusion steps | {config['checkpoint_dir']}" if config["checkpoint_dir"]
           else "no model")
    print(f"\n{config['dataset']} | mode {config['mode']} | {how}")
    print(f"  {m['examples']} examples ({m['true_candidates']} true candidates, {m['corrupted_candidates']} corrupted)")
    print(f"  detection   accuracy {fmt(m['detection_accuracy'])}   flags corrupted {fmt(m['flags_corrupted (recall)'])}"
          f"   accepts true {fmt(m['accepts_true (specificity)'])}   precision {fmt(m['precision'])}"
          f"   F1 {fmt(m['f1'])}   unparsable {fmt(m['unparsable'])}")
    print(f"  repair      exact {fmt(m['repair_exact'])}   exact when flagged {fmt(m['repair_exact_when_flagged'])}"
          f"   boxes right {fmt(m['repair_box_accuracy'])}")
    print(f"  adopted state is the true next state: {fmt(m['adopted_state_accuracy'])}")
    if "written_state_accuracy" in m:
        print(f"  written state   is the true next state {fmt(m['written_state_accuracy'])}"
              f"   unreadable {fmt(m['written_state_unreadable'])}"
              f"   verdict agrees with it {fmt(m['verdict_agrees_with_written_state'])}")
    if "verdict_from_written_state" in m:
        d = m["verdict_from_written_state"]
        print(f"  verdict read off the written state (Yes exactly when it equals the candidate): detection "
              f"{fmt(d['detection_accuracy'])}   flags corrupted {fmt(d['flags_corrupted (recall)'])}"
              f"   accepts true {fmt(d['accepts_true (specificity)'])}")
    extra = "   state right   state = candidate" if "written_state_accuracy" in m else ""
    print(f"  corrupted candidates by error kind / location:      n   flagged   repaired{extra}")
    for name, b in list(m["by_error_kind"].items()) + list(m["by_error_location"].items()):
        cols = f"      {fmt(b['state_right'])}        {fmt(b['wrote_candidate'])}" if "state_right" in b else ""
        print(f"    {name:<30} {b['n']:>6}    {fmt(b['flagged'])}    {fmt(b['repaired_exactly'])}{cols}")
    print("  all examples by action:      n   detection   adopted state")
    for name, b in m["by_action"].items():
        print(f"    {name:<10} {b['n']:>12}    {fmt(b['detection_accuracy'])}      {fmt(b['adopted_state_accuracy'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llamafactory_dir", required=True)
    ap.add_argument("--checkpoint_dir", help="not used by --mode untouched_rule")
    ap.add_argument("--dataset", default="boxes_corr_dev", help="registered correction split")
    ap.add_argument("--mode", choices=["direct", "tracker", "untouched_rule"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cutoff_len", type=int,
                    help="the checkpoint's training value: 256 for the clean model (tracker), 320 for correction")
    ap.add_argument("--model_name_or_path", default="gpt2-medium")
    ap.add_argument("--diffusion_steps", type=int, default=64)
    ap.add_argument("--logits_temp", type=float, default=0.98)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N steps (2N examples)")
    ap.add_argument("--num_boxes", type=int, default=7)
    args = ap.parse_args()
    use_model = args.mode != "untouched_rule"
    if use_model and not (args.checkpoint_dir and args.cutoff_len):
        sys.exit("--checkpoint_dir and --cutoff_len are required in direct and tracker mode")

    rows = read_rows(resolve_dataset_file(args.llamafactory_dir, args.dataset))
    if args.limit:
        steps = set(list(dict.fromkeys((r["sample_id"], r["step"]) for r in rows))[:args.limit])
        rows = [r for r in rows if (r["sample_id"], r["step"]) in steps]
    os.makedirs(args.out_dir, exist_ok=True)
    config = {k: getattr(args, k) for k in ("dataset", "mode", "model_name_or_path", "cutoff_len",
                                            "diffusion_steps", "logits_temp", "dtype", "limit")}
    config["checkpoint_dir"] = os.path.abspath(args.checkpoint_dir) if use_model else None
    config_path = os.path.join(args.out_dir, "eval_config.json")
    if os.path.exists(config_path) and json.load(open(config_path)) != config:
        sys.exit(f"{args.out_dir} holds results for a different setup ({config_path}); use another --out_dir.")
    write_json(config_path, config)

    if not use_model:
        recs, metrics = summarize(rows, judge_untouched_rule(rows, args.num_boxes), args.num_boxes)
        return finish(args, config, recs, {**config, **metrics})

    queries = queries_for(rows, args.mode, args.num_boxes)
    raw_path = os.path.join(args.out_dir, "raw_predictions.jsonl")
    preds = {r["qid"]: r for r in read_records(raw_path)} if os.path.exists(raw_path) else {}
    todo = [q for q in queries if q["qid"] not in preds]
    print(f"[correction] {len(rows)} examples, {len(queries)} inputs to decode ({args.mode} mode), "
          f"{len(queries) - len(todo)} already done", flush=True)
    if todo:
        generate = load_generator(args.llamafactory_dir, args.checkpoint_dir, args.cutoff_len, args.diffusion_steps,
                                  args.logits_temp, args.dtype, args.model_name_or_path)
        start = time.time()
        with open(raw_path, "a") as out:
            for b in range(0, len(todo), args.batch_size):
                batch = todo[b:b + args.batch_size]
                answers, truncated = generate(batch)
                for q, answer, cut in zip(batch, answers, truncated):
                    preds[q["qid"]] = {"qid": q["qid"], "pred": answer, "truncated": cut}
                    out.write(json.dumps(preds[q["qid"]]) + "\n")
                out.flush()
                done, rate_ = b + len(batch), (b + len(batch)) / (time.time() - start)
                print(f"[correction] {done}/{len(todo)}  {rate_:.1f} inputs/s  "
                      f"eta {(len(todo) - done) / rate_ / 60:.1f} min", flush=True)

    truncated = sum(preds[q["qid"]]["truncated"] for q in queries)
    if truncated:
        print(f"WARNING: {truncated} inputs were cut at cutoff_len={args.cutoff_len}; raise it.")
    first_true = next(r for r in rows if r["label"] == "CORRECT")
    written = args.mode == "tracker" or parse_direct(first_true["output"], args.num_boxes)[1] is not None
    judged = judge(rows, preds, args.mode, args.num_boxes)
    recs, metrics = summarize(rows, judged, args.num_boxes, written)
    if args.mode == "direct" and written:  # the verdict implied by the state the model wrote
        derived = [("CORRECT" if state is not None and state == parse_state(r["candidate"], args.num_boxes)
                    else "INCORRECT", state) for r, (_, state) in zip(rows, judged)]
        _, d = summarize(rows, derived, args.num_boxes)
        metrics["verdict_from_written_state"] = {k: d[k] for k in (
            "detection_accuracy", "flags_corrupted (recall)", "accepts_true (specificity)", "precision", "f1")}
    finish(args, config, recs, {**config, **metrics, "truncated_inputs": truncated})


def finish(args, config, recs, metrics):
    write_json(os.path.join(args.out_dir, "metrics.json"), metrics)
    with open(os.path.join(args.out_dir, "predictions.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    report(metrics, config)
    print(f"  -> {os.path.join(args.out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
