#!/usr/bin/env python
"""Error-correction data for Boxes: true trajectories, one erroneous candidate per step, teacher-forced examples.

Trajectories (initial state + 12 operations) come from Kim & Schuster's generate_boxes_data.py with the Base-split
settings the clean model was trained on: 7 boxes, on average 2 and at most 3 objects per box, 12 operations.
(generate_erroneous_states.py defaults to 1 object per box and 10 operations, which is a different world.)

For every operation, the true next state gets one error. --errors picks the kinds, uniformly among those that
apply at that step. Default: one atomic edit of the true next state,
    add     an object that is in no box appears in a box
    remove  an object disappears from its box
    move    an object is in another box than it should be
using the helpers of the teammate's generate_erroneous_states.py (imported, not modified), so its validity rules
hold: no object is in two boxes, no box goes over capacity, and the result always differs from the truth.
"swap" and the teammate's types (stale, partial, wrong_target, unrelated, random) can be listed too.

Splits are by whole trajectory, because consecutive steps share states. Test is generated first, then dev, then
train, so changing --train_trajectories or --train_action_box_share never changes dev or test. No initial state
occurs twice. --train_action_box_share puts more training errors in the boxes the action changed, where copying the
proposed state is wrong and the model has to apply the action (by default only ~26% of errors involve those boxes).

Each step becomes two examples. The prompt always holds the TRUE previous state, so the model's own predictions are
never fed forward (teacher forcing):
    instruction  "<true previous state> <action> Proposed state: <candidate>"
    output (--answer_format full, default)
                 "Yes. <true next state>"          candidate = true next state
                 "No. <true next state>"           candidate = erroneous state
    output (--answer_format short, the first experiment's format)
                 "CORRECT"                         candidate = true next state
                 "INCORRECT. <true next state>"    candidate = erroneous state
In the short format the rest of the answer gives the verdict away during masked-diffusion training (padding right
after the verdict means CORRECT, state text means INCORRECT), so the model rarely learns to decide from the prompt.
In the full format the two answers of a step are identical except for one verdict token. Yes/No are used because
they are one GPT-2 token each; CORRECT and INCORRECT are 2 and 3 tokens, which would shift every later token.
Metadata kept per row for evaluation (LLaMA-Factory ignores it): sample_id, step, action, action_type,
prev_state, next_state, candidate, label, error_kind, error_detail, error_on_action_box,
candidate_equals_previous.

Registered in LLaMA-Factory/data/dataset_info.json as boxes_corr_{train,dev,test,dev_loss}.
"""
import argparse
import copy
import importlib.util
import json
import os
import random
import shutil
import sys
from collections import Counter

import numpy as np

from boxes_common import parse_state
from convert_boxes import git_exclude, write_rows

PROPOSED = "Proposed state:"
ANSWERS = {  # (answer for a true candidate, answer for a corrupted one), given the true next state
    "full": (lambda state: f"Yes. {state}", lambda state: f"No. {state}"),
    "short": (lambda state: "CORRECT", lambda state: f"INCORRECT. {state}"),
}
EDIT_KINDS = ("add", "remove", "move", "swap")
TEAMMATE_KINDS = ("stale", "partial", "wrong_target", "unrelated", "random")


def load_generators(boxes_repo, teammate_script):
    sys.path.insert(0, os.path.join(boxes_repo, "src", "dataset_generation"))  # generate_boxes_data.py
    spec = importlib.util.spec_from_file_location("generate_erroneous_states", teammate_script)
    teammate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teammate)
    import generate_boxes_data

    return generate_boxes_data, teammate


def single_edit(correct, rng, kind, tm, near=None):
    """One atomic error on the true next state, or None if this kind is impossible here.

    near: if given, the edit must involve one of these boxes (the boxes the action changed).
    """
    state = copy.deepcopy(correct)
    cap = tm._capacity(state)
    nonempty = [b for b in range(state.num_boxes) if state.boxes[b]]
    has_room = [b for b in range(state.num_boxes) if len(state.boxes[b]) < cap]
    if kind == "add":
        boxes = has_room if near is None else [b for b in has_room if b in near]
        if not boxes or not state.void:
            return None
        box, obj = rng.choice(boxes), rng.choice(sorted(state.void))
        tm._put(state, obj, box)
        return state, {"object": obj, "to_box": box}
    if kind == "remove":
        boxes = nonempty if near is None else [b for b in nonempty if b in near]
        if not boxes:
            return None
        box = rng.choice(boxes)
        obj = rng.choice(sorted(state.boxes[box]))
        tm._put(state, obj, None)
        return state, {"object": obj, "from_box": box}
    if kind == "move":
        if near is None:
            sources = [s for s in nonempty if any(d != s for d in has_room)]
            if not sources:
                return None
            src = rng.choice(sources)
            dst = rng.choice([d for d in has_room if d != src])
        else:
            pairs = [(a, b) for a in nonempty for b in has_room if a != b and (a in near or b in near)]
            if not pairs:
                return None
            src, dst = rng.choice(pairs)
        obj = rng.choice(sorted(state.boxes[src]))
        tm._put(state, obj, dst)
        return state, {"object": obj, "from_box": src, "to_box": dst}
    if kind == "swap":
        if near is None:
            if len(nonempty) < 2:
                return None
            b1, b2 = rng.sample(nonempty, 2)
        else:
            pairs = [(a, b) for a in nonempty for b in nonempty if a < b and (a in near or b in near)]
            if not pairs:
                return None
            b1, b2 = rng.choice(pairs)
        o1, o2 = rng.choice(sorted(state.boxes[b1])), rng.choice(sorted(state.boxes[b2]))
        tm._put(state, o1, b2)
        tm._put(state, o2, b1)
        return state, {"objects": [o1, o2], "boxes": [b1, b2]}
    raise ValueError(kind)


def make_error(previous, correct, rng, kinds, tm, max_edits, near=None):
    for kind in rng.sample(kinds, len(kinds)):  # first applicable kind of a random order = uniform among them
        if kind in EDIT_KINDS:
            made = single_edit(correct, rng, kind, tm, near)
            if made is not None and made[0] != correct:
                return kind, made[0], made[1]
        else:  # the teammate's own error types, exactly as their script makes them
            state, used, edits = tm.make_erroneous_state(previous, correct, rng, error_types=[kind], max_edits=max_edits)
            return used, state, {"edits": edits}
    raise RuntimeError(f"none of {kinds} applies to:\n{correct}")


def error_location(row):
    """Where a corrupted candidate is wrong, relative to the boxes the action changed."""
    prev, truth, cand = (parse_state(row[k]) for k in ("prev_state", "next_state", "candidate"))
    wrong = {k for k in truth if cand[k] != truth[k]}
    touched = {k for k in truth if prev[k] != truth[k]}
    return "action boxes only" if wrong <= touched else "untouched boxes only" if not wrong & touched else "both"


def key(state):
    return tuple(frozenset(b) for b in state.boxes)


def build_examples(sample_id, ops, states, rng, args, tm, train=False):
    rows = []
    for step in range(1, len(states)):
        prev, nxt, action = states[step - 1], states[step], ops[step]
        action_boxes = {b for b in range(nxt.num_boxes) if prev.boxes[b] != nxt.boxes[b]}
        near = None  # only drawn for train when asked, so dev, test and the default train data never change
        if train and args.train_action_box_share > 0 and rng.random() < args.train_action_box_share:
            near = action_boxes
        try:
            kind, wrong, detail = make_error(prev, nxt, rng, args.errors, tm, args.max_edits, near)
        except RuntimeError:  # no error kind can touch the action's boxes here
            kind, wrong, detail = make_error(prev, nxt, rng, args.errors, tm, args.max_edits)
        error_boxes = {b for b in range(nxt.num_boxes) if wrong.boxes[b] != nxt.boxes[b]}
        base = {
            "sample_id": sample_id, "step": step, "action": action, "action_type": action.split()[0].lower(),
            "prev_state": prev.state_description(), "next_state": nxt.state_description(),
        }
        for label, cand in (("CORRECT", nxt), ("INCORRECT", wrong)):
            corrupt = label == "INCORRECT"
            desc = cand.state_description()
            for text, state in ((base["prev_state"], prev), (base["next_state"], nxt), (desc, cand)):
                assert parse_state(text, args.num_boxes) == dict(enumerate(key(state))), text
            rows.append({
                "instruction": f"{base['prev_state']} {action} {PROPOSED} {desc}",
                "output": ANSWERS[args.answer_format][corrupt](base["next_state"]),
                **base,
                "candidate": desc,
                "label": label,
                "error_kind": kind if corrupt else "none",
                "error_detail": json.dumps(detail) if corrupt else "",
                "error_on_action_box": bool(corrupt and error_boxes & action_boxes),
                "candidate_equals_previous": key(cand) == key(prev),
            })
    return rows


def main():
    # generate_boxes_data.py samples from sets of strings, whose order depends on the hash seed; fix it
    # (as generate_erroneous_states.py does) so the same arguments always give the same data.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes_repo", required=True, help="entity-tracking-lms clone")
    ap.add_argument("--llamafactory_dir", required=True, help="DiffuLLaMA/LLaMA-Factory")
    ap.add_argument("--teammate_script", default=os.path.join(here, "generate_erroneous_states.py"))
    ap.add_argument("--answer_format", choices=sorted(ANSWERS), default="full",
                    help="full: Yes/No + the true next state for every example; short: the first experiment's")
    ap.add_argument("--errors", default="add,remove,move",
                    help=f"comma-separated, from: {', '.join(EDIT_KINDS + TEAMMATE_KINDS)}")
    ap.add_argument("--max_edits", type=int, default=2, help="for the teammate's 'unrelated' and 'random' types")
    ap.add_argument("--train_action_box_share", type=float, default=0.0,
                    help="share of TRAIN steps whose add/remove/move error must involve a box the action changed "
                         "(e.g. 0.5); dev and test are unaffected")
    ap.add_argument("--train_trajectories", type=int, default=4000)
    ap.add_argument("--dev_trajectories", type=int, default=200)
    ap.add_argument("--test_trajectories", type=int, default=500)
    ap.add_argument("--dev_loss_rows", type=int, default=1024, help="dev rows for the loss logged during training")
    ap.add_argument("--num_boxes", type=int, default=7)
    ap.add_argument("--expected_num_items_per_box", type=int, default=2)
    ap.add_argument("--max_items_per_box", type=int, default=3)
    ap.add_argument("--num_operations", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2255, help="trajectories (generate_boxes_data.py's default)")
    ap.add_argument("--error_seed", type=int, default=None, help="errors (default: --seed + 1)")
    ap.add_argument("--subdir", default="boxes_correction", help="folder under LLaMA-Factory/data/")
    args = ap.parse_args()
    args.errors = [e.strip() for e in args.errors.split(",") if e.strip()]
    unknown = set(args.errors) - set(EDIT_KINDS + TEAMMATE_KINDS)
    if unknown or not args.errors:
        sys.exit(f"unknown or empty --errors: {sorted(unknown)}")

    gbd, tm = load_generators(args.boxes_repo, args.teammate_script)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed + 1 if args.error_seed is None else args.error_seed)
    objects = gbd.load_objects_from_csv(os.path.join(args.boxes_repo, "data", "objects_with_bnc_frequency.csv"))

    seen, splits, sample_id = set(), {}, 0
    for split, n in (("test", args.test_trajectories), ("dev", args.dev_trajectories),
                     ("train", args.train_trajectories)):
        rows, kept = [], 0
        while kept < n:
            initial = gbd.WorldState.sample_initial_world_state(
                all_objects=objects, num_boxes=args.num_boxes, max_items_per_box=args.max_items_per_box,
                expected_num_items_per_box=args.expected_num_items_per_box)
            ops, states, _ = gbd.sample_operation_sequences(
                initial, list(gbd._OPERATIONS_DICT.keys()), list(range(args.num_boxes)), args.num_operations)
            if key(states[0]) not in seen:
                seen.add(key(states[0]))
                rows += build_examples(sample_id, ops, states, rng, args, tm, train=split == "train")
                kept += 1
            sample_id += 1
        splits[split] = rows

    data_dir = os.path.join(args.llamafactory_dir, "data")
    out_dir = os.path.join(data_dir, args.subdir)
    os.makedirs(out_dir, exist_ok=True)
    git_exclude(out_dir)
    splits["dev_loss"] = random.Random(args.seed).sample(splits["dev"], min(args.dev_loss_rows, len(splits["dev"])))
    info_path = os.path.join(data_dir, "dataset_info.json")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    backup = os.path.join(out_dir, "dataset_info.json.orig")
    if not os.path.exists(backup):
        shutil.copyfile(info_path, backup)
    for name, rows in splits.items():
        file_name = f"{args.subdir}/corr_{name}.json"
        write_rows(os.path.join(data_dir, file_name), rows)
        info[f"boxes_corr_{name}"] = {"file_name": file_name, "columns": {"prompt": "instruction", "response": "output"}}
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(out_dir, "generation_args.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items() if k not in ("llamafactory_dir",)}, f, indent=2)

    print(f"Registered in {info_path}:")
    for name, rows in splits.items():
        print(f"  boxes_corr_{name:<9} {len(rows):>7} examples from {len({r['sample_id'] for r in rows}):>5} trajectories")
    corrupt = [r for r in splits["train"] if r["label"] == "INCORRECT"]
    kinds = Counter(r["error_kind"] for r in corrupt)
    where = Counter(error_location(r) for r in corrupt)
    print("Train errors:", ", ".join(f"{k} {v / len(corrupt):.1%}" for k, v in kinds.most_common()),
          f"| identical to the previous state: {sum(r['candidate_equals_previous'] for r in corrupt) / len(corrupt):.1%}")
    print("Wrong boxes of each corrupted candidate:",
          ", ".join(f"{k} {where[k] / len(corrupt):.1%}" for k in ("action boxes only", "untouched boxes only", "both")))
    for r in splits["train"][2:4]:
        print(f"\n[{r['label']}, {r['error_kind']}]\n  instruction: {r['instruction']}\n  output:      {r['output']}")


if __name__ == "__main__":
    main()
