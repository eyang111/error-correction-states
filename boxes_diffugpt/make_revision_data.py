#!/usr/bin/env python
"""Data for the revision experiment: an uncertain start, deterministic commands, and a late fact.

Each episode is a small Boxes world (7 boxes, at most 3 objects each) with m=1 uncertain object: the input says
"the key is in Box 1 or Box 2", lists every other object, and gives --steps commands. Commands never mention the
uncertain object, but "move the contents of Box X to Box Y" carries it along, so where it started changes later
states. Commands are sampled so they are valid in BOTH possible worlds, and only then is the true world drawn (50/50),
so the input says nothing about which one is true.

The output is the true trajectory, State 0 (the resolved start) to State n, in a fixed-length format: every box is
" Box k: o1 o2 o3 ;" with "-" for empty slots, so every box at every step sits at a known token position (all 100
Boxes objects are single GPT-2 tokens). A fact can then be pinned at its position inside the model's own output.

Training rows teach only "input -> trajectory" (no revision-specific training):
  rev_train        input: uncertain start + commands
  rev_train_fact   the same episodes with an observation appended to the input: for the AR upper bound only
Evaluation episodes (rev_dev, rev_test) also carry the late fact: the true contents of one box at a step >= 1 where
the two worlds differ, so the fact always settles the uncertainty. Whether it contradicts a model's draft depends on
the draft. They also keep the other world's trajectory (what a wrong guess looks like) and the input with the fact
appended (for an AR model trained on rev_train_fact).
"""
import argparse
import copy
import csv
import json
import os
import random
import shutil
import sys

from convert_boxes import git_exclude, write_rows

EMPTY = "-"
KINDS = (("contents", 0.35), ("move", 0.25), ("remove", 0.2), ("put", 0.2))


def box_text(k, objs, cap):
    return f" Box {k}: " + " ".join(sorted(objs) + [EMPTY] * (cap - len(objs))) + " ;"


def state_text(t, state, cap):
    return f" State {t}:" + "".join(box_text(k, b, cap) for k, b in enumerate(state))


def trajectory_text(states, cap):
    return "".join(state_text(t, s, cap) for t, s in enumerate(states))


def fact_text(step, box, objs, cap):
    """The observation as it is appended to the input for the fact-in-prompt variant."""
    return f" Observation: State {step}:" + box_text(box, objs, cap)


def objs_text(objs):
    return " and ".join(f"the {o}" for o in sorted(objs))


def command_text(c):
    if c["kind"] == "contents":
        return f"move the contents of Box {c['src']} to Box {c['dst']}."
    if c["kind"] == "move":
        return f"move {objs_text(c['objs'])} from Box {c['src']} to Box {c['dst']}."
    if c["kind"] == "remove":
        return f"remove {objs_text(c['objs'])} from Box {c['src']}."
    return f"put {objs_text(c['objs'])} into Box {c['dst']}."


def apply(state, c):
    s = [set(b) for b in state]
    if c["kind"] == "contents":
        s[c["dst"]] |= s[c["src"]]
        s[c["src"]] = set()
    elif c["kind"] == "move":
        s[c["src"]] -= set(c["objs"])
        s[c["dst"]] |= set(c["objs"])
    elif c["kind"] == "remove":
        s[c["src"]] -= set(c["objs"])
    else:
        s[c["dst"]] |= set(c["objs"])
    return s


def valid(state, c, cap):
    if c["kind"] in ("move", "remove") and not set(c["objs"]) <= state[c["src"]]:
        return False
    return all(len(b) <= cap for b in apply(state, c))


def sample_command(wa, wb, objects, u, rng, cap, focus):
    """A command valid in both worlds; it never names the uncertain object u.

    With probability `focus`, a "move the contents" command starts from a box that holds u in one of the two worlds
    (picked evenly between them, so the commands still say nothing about which world is true).
    """
    n = len(wa)
    homes = [next(k for k, box in enumerate(w) if u in box) for w in (wa, wb)]
    placed = set().union(*wa) | set().union(*wb)
    void = sorted(o for o in objects if o not in placed and o != u)
    for _ in range(200):
        r, acc = rng.random(), 0.0
        kind = next(k for k, p in KINDS if (acc := acc + p) >= r)
        if kind == "contents":
            if rng.random() < focus:
                src = rng.choice(homes)
                dst = rng.choice([k for k in range(n) if k != src])
            else:
                src, dst = rng.sample(range(n), 2)
            if not (wa[src] or wb[src]):
                continue
            c = {"kind": kind, "src": src, "dst": dst}
        elif kind in ("move", "remove"):
            sources = [k for k in range(n) if wa[k] - {u}]  # the certain objects are the same in both worlds
            if not sources:
                continue
            src = rng.choice(sources)
            certain = sorted(wa[src] - {u})
            objs = rng.sample(certain, rng.randint(1, len(certain)))
            c = {"kind": kind, "src": src, "objs": objs}
            if kind == "move":
                c["dst"] = rng.choice([k for k in range(n) if k != src])
        else:
            if not void:
                continue
            c = {"kind": kind, "dst": rng.randrange(n), "objs": rng.sample(void, min(len(void), rng.randint(1, 2)))}
        if valid(wa, c, cap) and valid(wb, c, cap):
            return c
    return None


def make_episode(rng, objects, args):
    weights = [0.135, 0.27, 0.27, 0.325]  # Poisson(2) capped at 3, as in the Boxes Base split
    while True:
        u = rng.choice(objects)
        pool = [o for o in objects if o != u]
        rng.shuffle(pool)
        start = []
        for _ in range(args.num_boxes):
            k = rng.choices(range(args.max_items + 1), weights=weights[:args.max_items + 1])[0]
            start.append(set(pool[:k]))
            pool = pool[k:]
        roomy = [k for k in range(args.num_boxes) if len(start[k]) < args.max_items]
        if len(roomy) < 2:
            continue
        a, b = sorted(rng.sample(roomy, 2))
        worlds = {a: [copy.deepcopy(start)], b: [copy.deepcopy(start)]}
        worlds[a][0][a].add(u)
        worlds[b][0][b].add(u)
        commands = []
        for _ in range(args.steps):
            c = sample_command(worlds[a][-1], worlds[b][-1], objects, u, rng, args.max_items, args.focus)
            if c is None:
                break
            commands.append(c)
            for w in worlds.values():
                w.append(apply(w[-1], c))
        differ = [t for t in range(1, args.steps + 1)
                  if len(commands) == args.steps and worlds[a][t] != worlds[b][t]]
        if not differ:
            continue
        true_box = rng.choice([a, b])  # drawn only after the commands, so the input cannot leak it
        other_box = b if true_box == a else a
        true, other = worlds[true_box], worlds[other_box]
        prompt = ("Start:" + "".join(box_text(k, s, args.max_items) for k, s in enumerate(start))
                  + f" Unknown: the {u} is in Box {a} or Box {b}."
                  + "".join(f" Step {t}: {command_text(c)}" for t, c in enumerate(commands, 1)))
        return {"prompt": prompt, "true": true, "other": other, "differ": differ, "u": u, "candidates": (a, b),
                "true_box": true_box, "moved": len({next(k for k, s in enumerate(st) if u in s) for st in true}) > 1}


def pick_fact(ep, rng, cap):
    step = rng.choice(ep["differ"])
    boxes = [k for k in range(len(ep["true"][step])) if ep["true"][step][k] != ep["other"][step][k]]
    box = rng.choice(boxes)
    return step, box, sorted(ep["true"][step][box])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes_repo", required=True, help="entity-tracking-lms clone (for the object vocabulary)")
    ap.add_argument("--llamafactory_dir", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--num_boxes", type=int, default=7)
    ap.add_argument("--max_items", type=int, default=3)
    ap.add_argument("--train_episodes", type=int, default=40000)
    ap.add_argument("--dev_episodes", type=int, default=500)
    ap.add_argument("--test_episodes", type=int, default=1000)
    ap.add_argument("--dev_loss_rows", type=int, default=512)
    ap.add_argument("--focus", type=float, default=0.5,
                    help="share of 'move the contents' commands aimed at a box that may hold the uncertain object")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subdir", default="boxes_revision")
    args = ap.parse_args()

    with open(os.path.join(args.boxes_repo, "data", "objects_with_bnc_frequency.csv"), encoding="utf-8-sig") as f:
        objects = sorted(r["object_name"] for r in csv.DictReader(f))
    rng = random.Random(args.seed)
    cap = args.max_items
    seen, out = set(), {"train": [], "train_fact": [], "dev": [], "test": []}
    for split, n in (("test", args.test_episodes), ("dev", args.dev_episodes), ("train", args.train_episodes)):
        made = 0
        while made < n:
            ep = make_episode(rng, objects, args)
            if ep["prompt"] in seen:
                continue
            seen.add(ep["prompt"])
            eid = f"{split}-{made}"
            output = trajectory_text(ep["true"], cap)
            step, box, objs = pick_fact(ep, rng, cap)
            observed = ep["prompt"] + fact_text(step, box, objs, cap)
            if split == "train":
                out["train"].append({"instruction": ep["prompt"], "output": output, "episode_id": eid})
                out["train_fact"].append({"instruction": observed, "output": output, "episode_id": eid})
            else:
                out[split].append({
                    "instruction": ep["prompt"], "output": output, "episode_id": eid,
                    "other_world_output": trajectory_text(ep["other"], cap),
                    "fact_step": step, "fact_box": box, "fact_slots": box_text(box, objs, cap),
                    "instruction_with_fact": observed, "uncertain_object": ep["u"],
                    "candidates": f"{ep['candidates'][0]},{ep['candidates'][1]}", "true_box": ep["true_box"],
                    "object_moved": ep["moved"], "steps": args.steps,
                })
            made += 1

    data_dir = os.path.join(args.llamafactory_dir, "data")
    info_path = os.path.join(data_dir, "dataset_info.json")
    out_dir = os.path.join(data_dir, args.subdir)
    os.makedirs(out_dir, exist_ok=True)
    git_exclude(out_dir)
    out["dev_loss"] = random.Random(args.seed).sample(out["dev"], min(args.dev_loss_rows, len(out["dev"])))
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    backup = os.path.join(out_dir, "dataset_info.json.orig")
    if not os.path.exists(backup):
        shutil.copyfile(info_path, backup)
    for name, rows in out.items():
        file_name = f"{args.subdir}/rev_{name}.json"
        write_rows(os.path.join(data_dir, file_name), rows)
        info[f"rev_{name}"] = {"file_name": file_name, "columns": {"prompt": "instruction", "response": "output"}}
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(out_dir, "generation_args.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items() if k != "llamafactory_dir"}, f, indent=2)

    print(f"Registered in {info_path}:")
    for name, rows in out.items():
        print(f"  rev_{name:<11} {len(rows):>6} rows")
    dev = out["dev"]
    print(f"Dev: uncertain object moved during the episode in {sum(r['object_moved'] for r in dev) / len(dev):.0%}; "
          f"fact at step " + ", ".join(f"{k}: {sum(r['fact_step'] == k for r in dev)}" for k in range(1, args.steps + 1)))
    ex = dev[0]
    print(f"\nExample input:  {ex['instruction']}\nTrue output:    {ex['output']}\n"
          f"Late fact:      State {ex['fact_step']}{ex['fact_slots']}")


if __name__ == "__main__":
    sys.exit(main())
