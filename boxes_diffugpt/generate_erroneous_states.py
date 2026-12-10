"""
Generate erroneous world states for the boxes task.

World states and operations are sampled with the code in generate_boxes_data.py
(imported, not copied), so the correct states are exactly the kind that script
produces. For every operation, this script also produces one *erroneous* state:
a state that is wrong after that operation, while the operation itself is kept.

Every erroneous state
  - is valid: no object is in two boxes and no box holds more than
    --max_items_per_box objects,
  - differs from the correct state in at least one box.

Error types (one is picked at random per state from those that apply):
  stale         the operation was not applied (the state before the operation)
  partial       only some of the objects the operation affects were moved, put or
                removed (needs an operation that affects 2+ objects)
  wrong_target  the objects went into a different box than the operation says
                (move and put operations)
  unrelated     the operation was applied correctly, but 1..--max_edits random edits
                were made to boxes the operation did not touch
  random        1..--max_edits random edits anywhere in the correct state

A random edit moves an object to another box, swaps two objects between boxes,
drops an object, or adds an object that is not in any box.

Output: one JSON line per operation with
  sample_id, step                which sequence and which operation (1 = first)
  action                         the operation, as in generate_boxes_data.py
  previous_state, correct_state  descriptions of the state before / after it
  erroneous_state                description of the erroneous state
  error_type, edits              how it was made
  erroneous_boxes                boxes whose contents differ from the correct state
  action_boxes                   boxes the operation changed

Example (same world settings as sample_dataset_nso_exp2_max3.sh):
    python3 src/dataset_generation/generate_erroneous_states.py \
        --expected_num_items_per_box 2 --max_items_per_box 3 --num_operations 12 \
        --output_file outputs/erroneous_states.jsonl

As a library:
    from generate_erroneous_states import make_erroneous_state
    state, error_type, edits = make_erroneous_state(previous, correct, rng)
"""

import argparse
import copy
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_boxes_data import (  # noqa: E402
    _OPERATIONS_DICT,
    WorldState,
    load_objects_from_csv,
    sample_operation_sequences,
)

ERROR_TYPES = ["stale", "partial", "wrong_target", "unrelated", "random"]
EDIT_TYPES = ["move", "swap", "drop", "add"]


# ---------------------------------------------------------------------------
# helpers

def _capacity(state):
    return state.max_items_per_box if state.max_items_per_box > 0 else float("inf")


def _locations(state):
    """{object: box} for every object that is in a box."""
    return {obj: b for b, box in enumerate(state.boxes) for obj in box}


def _put(state, obj, box):
    """Move obj (from wherever it is) into box, or out of all boxes if box is None.
    Keeps state.void consistent. Does not check capacity."""
    for b in state.boxes:
        b.discard(obj)
    state.void.discard(obj)
    if box is None:
        state.void.add(obj)
    else:
        state.boxes[box].add(obj)


def _differing_boxes(a, b):
    return [i for i in range(a.num_boxes) if a.boxes[i] != b.boxes[i]]


def _random_edit(state, rng, boxes=None):
    """Applies one random edit (in place), using only the given boxes.

    Returns a dict describing the edit, or None if no edit is possible.
    Lists are sorted before sampling so results depend only on rng.
    """
    boxes = list(range(state.num_boxes)) if boxes is None else sorted(boxes)
    cap = _capacity(state)
    nonempty = [b for b in boxes if state.boxes[b]]
    has_room = [b for b in boxes if len(state.boxes[b]) < cap]

    options = []
    if any(d != s for s in nonempty for d in has_room):
        options.append("move")
    if len(nonempty) >= 2:
        options.append("swap")
    if nonempty:
        options.append("drop")
    if has_room and state.void:
        options.append("add")
    if not options:
        return None

    kind = rng.choice(options)
    if kind == "move":
        src = rng.choice([s for s in nonempty if any(d != s for d in has_room)])
        dst = rng.choice([d for d in has_room if d != src])
        obj = rng.choice(sorted(state.boxes[src]))
        _put(state, obj, dst)
        return {"type": "move", "object": obj, "from_box": src, "to_box": dst}
    if kind == "swap":
        b1, b2 = rng.sample(nonempty, 2)
        o1, o2 = rng.choice(sorted(state.boxes[b1])), rng.choice(sorted(state.boxes[b2]))
        _put(state, o1, b2)
        _put(state, o2, b1)
        return {"type": "swap", "objects": [o1, o2], "boxes": [b1, b2]}
    if kind == "drop":
        box = rng.choice(nonempty)
        obj = rng.choice(sorted(state.boxes[box]))
        _put(state, obj, None)
        return {"type": "drop", "object": obj, "box": box}
    box = rng.choice(has_room)
    obj = rng.choice(sorted(state.void))
    _put(state, obj, box)
    return {"type": "add", "object": obj, "box": box}


# ---------------------------------------------------------------------------
# error types: each returns (state, edits) or None if it does not apply

def _stale(previous, correct, rng, max_edits):
    if previous == correct:
        return None
    return copy.deepcopy(previous), []


def _partial(previous, correct, rng, max_edits):
    before, after = _locations(previous), _locations(correct)
    changed = sorted(o for o in set(before) | set(after) if before.get(o) != after.get(o))
    if len(changed) < 2:
        return None
    applied = sorted(rng.sample(changed, rng.randint(1, len(changed) - 1)))
    state = copy.deepcopy(previous)
    for obj in applied:
        _put(state, obj, after.get(obj))
    # applying a subset of a valid operation never overfills a box
    return state, [{"type": "partial", "applied": applied,
                    "not_applied": [o for o in changed if o not in applied]}]


def _wrong_target(previous, correct, rng, max_edits):
    before, after = _locations(previous), _locations(correct)
    arrived = sorted(o for o in after if before.get(o) != after[o])
    if not arrived:
        return None  # remove operation: nothing went into a box
    target = after[arrived[0]]  # move and put operations have a single target box
    sources = {before[o] for o in arrived if o in before}
    cap = _capacity(correct)
    candidates = [b for b in range(correct.num_boxes)
                  if b != target and b not in sources
                  and len(correct.boxes[b]) + len(arrived) <= cap]
    if not candidates:
        return None
    wrong = rng.choice(candidates)
    state = copy.deepcopy(correct)
    for obj in arrived:
        _put(state, obj, wrong)
    return state, [{"type": "wrong_target", "objects": arrived,
                    "correct_box": target, "given_box": wrong}]


def _edits(correct, rng, max_edits, boxes=None):
    state = copy.deepcopy(correct)
    edits = []
    for _ in range(rng.randint(1, max_edits)):
        edit = _random_edit(state, rng, boxes)
        if edit is not None:
            edits.append(edit)
    return state, edits


def _unrelated(previous, correct, rng, max_edits):
    untouched = [b for b in range(correct.num_boxes) if previous.boxes[b] == correct.boxes[b]]
    if not untouched:
        return None
    return _edits(correct, rng, max_edits, boxes=untouched)


def _random(previous, correct, rng, max_edits):
    return _edits(correct, rng, max_edits)


_MAKERS = {"stale": _stale, "partial": _partial, "wrong_target": _wrong_target,
           "unrelated": _unrelated, "random": _random}


def make_erroneous_state(previous, correct, rng, error_types=ERROR_TYPES, max_edits=2,
                         max_attempts=100):
    """Returns (erroneous WorldState, error type, list of edits).

    previous: state before the operation; correct: state after it.
    Picks an error type at random among those in error_types that apply to this
    operation, and retries until the result differs from the correct state. If
    none of the given types applies (e.g. only "partial" for an operation that
    affects one object), it falls back to "random".
    """
    for _ in range(max_attempts):
        for kind in rng.sample(list(error_types), len(error_types)):
            made = _MAKERS[kind](previous, correct, rng, max_edits)
            if made is not None:
                break
        else:
            kind, made = "random", _random(previous, correct, rng, max_edits)
        if made[0] != correct:
            return made[0], kind, made[1]
    raise RuntimeError(f"could not make an erroneous state of types {error_types} for:\n{correct}")


# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("Generate erroneous states for the boxes task.")
    p.add_argument("--object_vocabulary_file", default="data/objects_with_bnc_frequency.csv")
    p.add_argument("--output_file", default="outputs/erroneous_states.jsonl")
    p.add_argument("--seed", type=int, default=2255,
                   help="Seed for sampling states and operations (as in generate_boxes_data.py).")
    p.add_argument("--error_seed", type=int, default=None,
                   help="Seed for the errors (default: --seed + 1).")
    p.add_argument("--num_samples", type=int, default=2200, help="Number of sequences.")
    p.add_argument("--num_boxes", type=int, default=7)
    p.add_argument("--expected_num_items_per_box", type=int, default=1)
    p.add_argument("--max_items_per_box", type=int, default=1)
    p.add_argument("--num_operations", type=int, default=10)
    p.add_argument("--zero_shot", action="store_true",
                   help="Describe empty boxes as 'contains nothing'.")
    p.add_argument("--all_contents_operation", action="store_true",
                   help="Use 'Move the contents of Box X to Box Y' when a whole box is moved.")
    p.add_argument("--error_types", default=",".join(ERROR_TYPES),
                   help=f"Comma-separated subset of: {', '.join(ERROR_TYPES)}.")
    p.add_argument("--max_edits", type=int, default=2,
                   help="Maximum number of random edits for the 'unrelated' and 'random' types.")
    return p.parse_args()


def main():
    # generate_boxes_data.py samples from Python sets of strings, whose order changes
    # between runs unless the hash seed is fixed; re-run with a fixed one.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    args = parse_args()
    error_types = [t.strip() for t in args.error_types.split(",") if t.strip()]
    unknown = set(error_types) - set(ERROR_TYPES)
    if unknown or not error_types:
        sys.exit(f"unknown or empty --error_types: {sorted(unknown)}; choose from {ERROR_TYPES}")
    assert args.max_edits >= 1, "--max_edits must be >= 1"

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed + 1 if args.error_seed is None else args.error_seed)

    objects = load_objects_from_csv(args.object_vocabulary_file)
    operations = list(_OPERATIONS_DICT.keys())
    box_names = list(range(args.num_boxes))

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    counts = {t: 0 for t in error_types}
    with open(args.output_file, "w", encoding="utf-8") as f:
        for sample_id in range(args.num_samples):
            initial = WorldState.sample_initial_world_state(
                all_objects=objects,
                num_boxes=args.num_boxes,
                max_items_per_box=args.max_items_per_box,
                expected_num_items_per_box=args.expected_num_items_per_box,
                zero_shot=args.zero_shot,
            )
            ops, states, _ = sample_operation_sequences(
                initial, operations, box_names, args.num_operations,
                all_contents_operation=args.all_contents_operation,
            )
            for step in range(1, len(states)):
                previous, correct = states[step - 1], states[step]
                wrong, kind, edits = make_erroneous_state(
                    previous, correct, rng, error_types=error_types, max_edits=args.max_edits)
                counts[kind] = counts.get(kind, 0) + 1  # "random" can appear as a fallback
                f.write(json.dumps({
                    "sample_id": sample_id,
                    "step": step,
                    "action": ops[step],
                    "previous_state": previous.state_description(),
                    "correct_state": correct.state_description(),
                    "erroneous_state": wrong.state_description(),
                    "error_type": kind,
                    "edits": edits,
                    "erroneous_boxes": _differing_boxes(wrong, correct),
                    "action_boxes": _differing_boxes(previous, correct),
                }) + "\n")

    total = sum(counts.values())
    print(f"wrote {total} erroneous states ({args.num_samples} sequences x "
          f"{args.num_operations} operations) to {args.output_file}")
    print("error types:", counts)


if __name__ == "__main__":
    main()
