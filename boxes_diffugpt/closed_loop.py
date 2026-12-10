#!/usr/bin/env python
"""Closed-loop error correction: the model's own state is fed back in at every step.

Each trajectory of a correction split starts from its verified (true) initial state. At every step the prompt is the
training prompt with the true previous state replaced by the model's OWN state from the step before:
    "<model's previous state> <action> Proposed state: <candidate>"
The candidate comes from the correction data: that step's true next state, or its corrupted state, chosen once per
step with probability --corrupt_share and a fixed --seed, so every model sees the same candidates. The state the
model writes becomes its previous state for the next step (if it is unreadable, the candidate is kept and the step is
counted as a fallback). Everything is scored against the TRUE trajectory, so a model whose state has drifted can only
get back on track by trusting a correct candidate.

Modes, as in eval_correction.py:
  direct   the correction-fine-tuned model writes "Yes/No. <state>"; its written state is carried forward
  tracker  the clean model answers "<its previous state> <action> Box k" for each box and never sees the candidate:
           plain closed-loop tracking, without help from candidates
  rule     no model: boxes the action names are taken from the candidate, the others copied from the previous state
To run another model (e.g. an autoregressive one) through the same loop, replace `generate` in main(): it takes rows
with "instruction" (the prompt) and "output" (the gold answer, for layout only) and returns (answers, truncated).

Writes to --out_dir: steps.jsonl (one record per trajectory and step; an interrupted run resumes from it) and
metrics.json. When --teacher_forced_dir points at an eval_correction.py run of the same checkpoint and decoding
settings, each step is also compared with teacher forcing (true previous state) on the same candidates, with the same
rule for unreadable outputs; step 1 is the same prompt in both, so it should match.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

from boxes_common import answer_items, load_generator, parse_state, read_rows, resolve_dataset_file
from eval_boxes import read_records, write_json
from eval_correction import parse_direct


def describe(state):
    """A parsed state back in the Boxes generator's exact wording (inverse of parse_state)."""
    parts = []
    for k in sorted(state):
        objs = sorted(state[k])
        parts.append((f"Box {k} contains " + " and ".join(f"the {o}" for o in objs)) if objs else f"Box {k} is empty")
    return ", ".join(parts) + "."


def corrupt_state(state, rng, objects, capacity=3):
    """One random edit of `state`, as in the correction data: an object that is in no box is added to a box, an object
    is removed, or an object is moved to another box. The kind is uniform among those possible; the result is a valid
    state (no box over capacity) that differs from `state`. Returns (state, kind, detail)."""
    placed = {o for b in state.values() for o in b}
    roomy = [k for k in sorted(state) if len(state[k]) < capacity]
    full = [k for k in sorted(state) if state[k]]
    absent = sorted(set(objects) - placed)
    kinds = [k for k, ok in (("add", absent and roomy), ("remove", full),
                             ("move", any(len(roomy) > (k in roomy) for k in full))) if ok]
    kind = rng.choice(kinds)
    new = {k: set(v) for k, v in state.items()}
    if kind == "add":
        obj, box = rng.choice(absent), rng.choice(roomy)
        new[box].add(obj)
        detail = {"object": obj, "to_box": box}
    elif kind == "remove":
        box = rng.choice(full)
        obj = rng.choice(sorted(state[box]))
        new[box].discard(obj)
        detail = {"object": obj, "from_box": box}
    else:
        src = rng.choice([k for k in full if len(roomy) > (k in roomy)])
        obj, dst = rng.choice(sorted(state[src])), rng.choice([k for k in roomy if k != src])
        new[src].discard(obj)
        new[dst].add(obj)
        detail = {"object": obj, "from_box": src, "to_box": dst}
    new = {k: frozenset(v) for k, v in new.items()}
    assert new != state
    return new, kind, detail


def load_trajectories(rows, corrupt_share, seed, limit, inject_after_step=None, inject_seed=0, num_boxes=7):
    """Trajectories in sample_id order; each step keeps either its true or its corrupted row (seeded choice).

    With inject_after_step=k, every trajectory also gets a planted error: after step k, the state carried forward is
    the TRUE state at step k with one random edit (corrupt_state), whatever the model wrote, so every trajectory and
    every model continue from exactly one error. The edit depends only on inject_seed and the trajectory."""
    pairs, steps_of = defaultdict(dict), defaultdict(list)
    for i, r in enumerate(rows):
        pairs[(r["sample_id"], r["step"])][r["label"]] = (i, r)
    for sid, t in pairs:
        steps_of[sid].append(t)
    objects = set()
    if inject_after_step is not None:  # the object vocabulary, for "add" errors
        for r in rows:
            for k in ("prev_state", "next_state"):
                objects |= {o for b in parse_state(r[k], num_boxes).values() for o in b}
    rng = random.Random(seed)
    trajectories = []
    for sid in sorted(steps_of)[:limit]:
        ts = sorted(steps_of[sid])
        assert ts == list(range(1, len(ts) + 1)), f"trajectory {sid} has steps {ts}"
        steps = []
        for t in ts:
            corrupt = rng.random() < corrupt_share
            index, row = pairs[(sid, t)]["INCORRECT" if corrupt else "CORRECT"]
            if t > 1:
                assert row["prev_state"] == pairs[(sid, t - 1)]["CORRECT"][1]["next_state"], (sid, t)
            steps.append({"step": t, "row": row, "row_index": index, "corrupt": corrupt})
        traj = {"sample_id": sid, "start": steps[0]["row"]["prev_state"], "steps": steps}
        if inject_after_step is not None:
            if not 1 <= inject_after_step < len(ts):
                raise ValueError(f"--inject_after_step must be between 1 and {len(ts) - 1}")
            truth = parse_state(pairs[(sid, inject_after_step)]["CORRECT"][1]["next_state"], num_boxes)
            state, kind, detail = corrupt_state(truth, random.Random(f"{inject_seed}:{sid}"), objects)
            traj["inject"] = {"after_step": inject_after_step, "state": state, "kind": kind, "detail": detail}
        trajectories.append(traj)
    return trajectories


def closed_loop_prompt(belief, row):
    """The training prompt of `row` with its true previous state replaced by `belief`."""
    assert row["instruction"].startswith(row["prev_state"] + " "), row["instruction"][:80]
    return describe(belief) + row["instruction"][len(row["prev_state"]):]


def box_answer(state, k):
    return ("contains " + " and ".join(f"the {o}" for o in sorted(state[k]))) if state[k] else "is empty"


def rule_state(belief, row, num_boxes):
    cand = parse_state(row["candidate"], num_boxes)
    named = {int(b) for b in re.findall(r"Box (\d+)", row["action"])}
    return {k: cand[k] if k in named else belief[k] for k in belief}


def make_predict(mode, generate, num_boxes):
    """predict([(belief, row), ...]) -> [(written state or None, raw output, truncated), ...]"""
    if mode == "rule":
        return lambda items: [(rule_state(b, r, num_boxes), "", False) for b, r in items]
    if mode == "direct":
        def predict(items):
            answers, truncated = generate([{"instruction": closed_loop_prompt(b, r), "output": r["output"]}
                                           for b, r in items])
            return [(parse_direct(a, num_boxes)[1], a, cut) for a, cut in zip(answers, truncated)]
        return predict

    def predict(items):  # tracker: one query per box, from the model's own previous state
        queries = []
        for b, r in items:
            truth = parse_state(r["next_state"], num_boxes)
            queries += [{"instruction": f"{describe(b)} {r['action']} Box {k}", "output": box_answer(truth, k)}
                        for k in range(num_boxes)]
        answers, truncated = generate(queries)
        out = []
        for i in range(len(items)):
            got = answers[i * num_boxes:(i + 1) * num_boxes]
            boxes = [answer_items(a) for a in got]
            state = None if any(x is None for x in boxes) else dict(enumerate(boxes))
            out.append((state, got, any(truncated[i * num_boxes:(i + 1) * num_boxes])))
        return out
    return predict


def carried(traj, step, state_out):
    """The state carried into the next step: the model's own, except right after a planted error."""
    inject = traj.get("inject")
    return inject["state"] if inject and inject["after_step"] == step["step"] else state_out


def run_loop(trajectories, predict, path, batch_items, num_boxes):
    """Step all trajectories forward together, appending one record per (trajectory, step) to `path`."""
    records = {(r["sample_id"], r["step"]): r for r in read_records(path)} if os.path.exists(path) else {}
    beliefs = {t["sample_id"]: parse_state(t["start"], num_boxes) for t in trajectories}
    n_steps = max(len(t["steps"]) for t in trajectories)
    with open(path, "a") as out:
        for i in range(n_steps):
            todo = []
            for traj in trajectories:
                if i >= len(traj["steps"]):
                    continue
                step = traj["steps"][i]
                done = records.get((traj["sample_id"], step["step"]))
                if done is not None:
                    beliefs[traj["sample_id"]] = carried(traj, step, parse_state(done["state_out"], num_boxes))
                else:
                    todo.append((traj, step))
            start = time.time()
            for b in range(0, len(todo), batch_items):
                chunk = todo[b:b + batch_items]
                preds = predict([(beliefs[traj["sample_id"]], step["row"]) for traj, step in chunk])
                for (traj, step), (written, raw, cut) in zip(chunk, preds):
                    row, sid = step["row"], traj["sample_id"]
                    state_out = written if written is not None else parse_state(row["candidate"], num_boxes)
                    rec = {"sample_id": sid, "step": step["step"], "candidate_true": not step["corrupt"],
                           "error_kind": row["error_kind"], "action_type": row["action_type"],
                           "state_in": describe(beliefs[sid]), "pred": raw, "state_out": describe(state_out),
                           "fallback": written is None, "truncated": cut}
                    if traj.get("inject", {}).get("after_step") == step["step"]:
                        rec["injected_state"] = describe(traj["inject"]["state"])
                    out.write(json.dumps(rec) + "\n")
                    records[(sid, step["step"])] = rec
                    beliefs[sid] = carried(traj, step, state_out)
                out.flush()
            if todo:
                print(f"[closed loop] step {i + 1}/{n_steps}: {len(todo)} trajectories in "
                      f"{time.time() - start:.0f}s", flush=True)
    return records


def teacher_forced_states(tf_dir, config, trajectories, num_boxes):
    """{(sample_id, step): state} from a matching eval_correction.py run (true previous state), or (None, reason)."""
    if config["mode"] == "rule":
        return {(t["sample_id"], s["step"]): rule_state(parse_state(s["row"]["prev_state"], num_boxes), s["row"],
                                                        num_boxes)
                for t in trajectories for s in t["steps"]}, None
    if not tf_dir:
        return None, "no --teacher_forced_dir given"
    cfg_path, raw_path = os.path.join(tf_dir, "eval_config.json"), os.path.join(tf_dir, "raw_predictions.jsonl")
    if not (os.path.isfile(cfg_path) and os.path.isfile(raw_path)):
        return None, f"no eval_correction.py results in {tf_dir}"
    cfg = json.load(open(cfg_path))
    for k in ("dataset", "mode", "checkpoint_dir", "cutoff_len", "diffusion_steps", "logits_temp", "dtype"):
        ours, theirs = config.get(k), cfg.get(k)
        if k == "checkpoint_dir" and ours and theirs:  # the same folder can be reached through symlinked paths
            ours, theirs = os.path.realpath(ours), os.path.realpath(theirs)
        if ours != theirs:
            return None, f"{tf_dir} used {k}={cfg.get(k)!r}, this run {config.get(k)!r}"
    if cfg.get("verdict_last"):
        return None, f"{tf_dir} used verdict-last decoding"
    preds = {r["qid"]: r["pred"] for r in read_records(raw_path)}
    states = {}
    for traj in trajectories:
        sid = traj["sample_id"]
        for s in traj["steps"]:
            state, qids = None, [f"{sid}-{s['step']}-{k}" for k in range(num_boxes)]
            if config["mode"] == "direct":
                if s["row_index"] not in preds:
                    continue
                state = parse_direct(preds[s["row_index"]], num_boxes)[1]
            else:
                if not all(q in preds for q in qids):
                    continue
                boxes = [answer_items(preds[q]) for q in qids]
                state = None if any(x is None for x in boxes) else dict(enumerate(boxes))
            # same rule as the loop: an unreadable output keeps the candidate
            states[(sid, s["step"])] = state if state is not None else parse_state(s["row"]["candidate"], num_boxes)
    return states, None


def rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def summarize_injection(trajectories, after):
    """Recovery from the planted error: every trajectory starts the step after it from exactly one wrong state."""
    k = trajectories[0]["inject"]["after_step"]
    horizon = len(after[0]["steps"])

    def block(items):
        firsts = [next((i + 1 for i, (right, _) in enumerate(a["steps"]) if right), None) for a in items]
        return {"n": len(items),
                "ever_recovered": rate(f is not None for f in firsts),
                "right_at_last_step": rate(a["steps"][-1][0] for a in items),
                "steps_to_first_recovery": rate(f for f in firsts if f is not None),
                "right_k_steps_after": [rate(a["steps"][i][0] for a in items) for i in range(horizon)]}

    first = [a["steps"][0] for a in after]
    return {"after_step": k, **block(after),
            "first_step_right_true_candidate": rate(r for r, c in first if c),
            "first_step_right_corrupted_candidate": rate(r for r, c in first if not c),
            "by_kind": {kind: block([a for a in after if a["kind"] == kind])
                        for kind in sorted({a["kind"] for a in after})}}


def summarize(trajectories, records, tf_states, num_boxes):
    by_step = defaultdict(lambda: defaultdict(list))
    after_right, after_wrong, accepts_true, flags_corrupt, all_right = [], [], [], [], []
    after_injection = []  # per trajectory: [(right, candidate true), ...] for each step after the planted error
    for traj in trajectories:
        sid, prev_right, every = traj["sample_id"], True, True  # the start state is verified
        inject = traj.get("inject")
        for s in traj["steps"]:
            rec, row = records[(sid, s["step"])], s["row"]
            truth = parse_state(row["next_state"], num_boxes)
            out, cand = parse_state(rec["state_out"], num_boxes), parse_state(row["candidate"], num_boxes)
            right = out == truth
            d = by_step[s["step"]]
            d["right"].append(right)
            d["prev_wrong"].append(not prev_right)
            if tf_states is not None and (sid, s["step"]) in tf_states:
                d["tf"].append(tf_states[(sid, s["step"])] == truth)
            (after_right if prev_right else after_wrong).append((right, rec["candidate_true"]))
            (accepts_true if rec["candidate_true"] else flags_corrupt).append(
                (out == cand) if rec["candidate_true"] else (out != cand))
            every &= right
            prev_right = right
            if inject:
                if s["step"] == inject["after_step"]:
                    prev_right = False  # the next step starts from the planted error, whatever was written
                    after_injection.append({"kind": inject["kind"], "steps": []})
                elif s["step"] > inject["after_step"]:
                    after_injection[-1]["steps"].append((right, rec["candidate_true"]))
        all_right.append(every)
    last = max(by_step)
    recs = list(records.values())

    def split(pairs, want):
        return {"all": rate(x == want for x, _ in pairs),
                "candidate_true": rate(x == want for x, c in pairs if c),
                "candidate_corrupted": rate(x == want for x, c in pairs if not c), "n": len(pairs)}

    tf_all = [x for d in by_step.values() for x in d["tf"]]
    out = {"injection": summarize_injection(trajectories, after_injection)} if after_injection else {}
    return {
        **out,
        "trajectories": len(trajectories),
        "final_state_accuracy": rate(by_step[last]["right"]),
        "all_states_right": rate(all_right),
        "state_accuracy_all_steps": rate(x for d in by_step.values() for x in d["right"]),
        "teacher_forced_state_accuracy": rate(tf_all),
        "accepts_true_candidates": rate(accepts_true),
        "flags_corrupted_candidates": rate(flags_corrupt),
        "after_a_right_state_goes_wrong": split(after_right, False),
        "after_a_wrong_state_recovers": split(after_wrong, True),
        "fallback_rate": rate(r["fallback"] for r in recs),
        "truncated_inputs": sum(r["truncated"] for r in recs),
        "by_step": [{"step": t, "n": len(d["right"]), "state_right": rate(d["right"]),
                     "teacher_forced": rate(d["tf"]), "previous_state_wrong": rate(d["prev_wrong"])}
                    for t, d in sorted(by_step.items())],
    }


def fmt(x):
    return "  -  " if x is None else f"{x:.3f}"


def report(m, config, tf_note):
    print(f"\nclosed loop | {config['dataset']} | mode {config['mode']} | {m['trajectories']} trajectories | "
          f"{config['corrupt_share']:.0%} corrupted candidates (seed {config['seed']})")
    if config["checkpoint_dir"]:
        print(f"  {config['checkpoint_dir']} | {config['diffusion_steps']} diffusion steps")
    print(f"  final state right {fmt(m['final_state_accuracy'])}   every state right {fmt(m['all_states_right'])}"
          f"   all steps {fmt(m['state_accuracy_all_steps'])} (teacher forced {fmt(m['teacher_forced_state_accuracy'])})")
    print(f"  accepts true candidates {fmt(m['accepts_true_candidates'])}   flags corrupted candidates "
          f"{fmt(m['flags_corrupted_candidates'])}   (written state compared with the candidate)")
    a, w = m["after_a_right_state_goes_wrong"], m["after_a_wrong_state_recovers"]
    print(f"  after a right state, goes wrong {fmt(a['all'])} (true candidate {fmt(a['candidate_true'])}, "
          f"corrupted {fmt(a['candidate_corrupted'])}; n={a['n']})")
    print(f"  after a wrong state, recovers   {fmt(w['all'])} (true candidate {fmt(w['candidate_true'])}, "
          f"corrupted {fmt(w['candidate_corrupted'])}; n={w['n']})")
    print(f"  unreadable outputs (kept the candidate) {fmt(m['fallback_rate'])}   truncated inputs {m['truncated_inputs']}")
    if tf_note:
        print(f"  (no teacher-forced comparison: {tf_note})")
    print("  step     n   state right   teacher forced   previous state wrong")
    for s in m["by_step"]:
        print(f"  {s['step']:>4}  {s['n']:>4}      {fmt(s['state_right'])}          {fmt(s['teacher_forced'])}"
              f"             {fmt(s['previous_state_wrong'])}")
    report_injection(m.get("injection"))


def report_injection(inj):
    if not inj:
        return
    print(f"\n  planted error after step {inj['after_step']} in all {inj['n']} trajectories (one random add/remove/move "
          f"applied to the true state)")
    print(f"  recovered at some later step {fmt(inj['ever_recovered'])}   right at the last step "
          f"{fmt(inj['right_at_last_step'])}   steps to the first recovery (mean, if any) "
          f"{fmt(inj['steps_to_first_recovery'])}")
    print(f"  right at the first step after the error: true candidate {fmt(inj['first_step_right_true_candidate'])}, "
          f"corrupted candidate {fmt(inj['first_step_right_corrupted_candidate'])}")
    print("  right k steps after the error: " + "  ".join(
        f"{i + 1}: {fmt(v)}" for i, v in enumerate(inj["right_k_steps_after"])))
    for kind, b in inj["by_kind"].items():
        print(f"    {kind:<7} n={b['n']:>4}   recovered at some point {fmt(b['ever_recovered'])}   right at the last step "
              f"{fmt(b['right_at_last_step'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llamafactory_dir", required=True)
    ap.add_argument("--dataset", default="boxes_corr_dev", help="registered correction split")
    ap.add_argument("--mode", choices=["direct", "tracker", "rule"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--checkpoint_dir", help="not used by --mode rule")
    ap.add_argument("--cutoff_len", type=int, help="the checkpoint's training value: 320 direct, 256 tracker")
    ap.add_argument("--model_name_or_path", default="gpt2-medium")
    ap.add_argument("--diffusion_steps", type=int, default=64)
    ap.add_argument("--logits_temp", type=float, default=0.98)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--batch_size", type=int, default=64, help="prompts per decoding batch")
    ap.add_argument("--corrupt_share", type=float, default=0.5, help="share of steps shown the corrupted candidate")
    ap.add_argument("--seed", type=int, default=0, help="which steps get the corrupted candidate")
    ap.add_argument("--limit", type=int, default=None, help="only the first N trajectories")
    ap.add_argument("--teacher_forced_dir", default=None, help="eval_correction.py results for the same checkpoint")
    ap.add_argument("--num_boxes", type=int, default=7)
    ap.add_argument("--inject_after_step", type=int, default=None,
                    help="plant one error in every trajectory: after this step, carry forward the true state with one "
                         "random add/remove/move instead of the model's own")
    ap.add_argument("--inject_seed", type=int, default=0, help="which error each trajectory gets")
    args = ap.parse_args()
    use_model = args.mode != "rule"
    if use_model and not (args.checkpoint_dir and args.cutoff_len):
        sys.exit("--checkpoint_dir and --cutoff_len are required in direct and tracker mode")

    rows = read_rows(resolve_dataset_file(args.llamafactory_dir, args.dataset))
    try:
        trajectories = load_trajectories(rows, args.corrupt_share, args.seed, args.limit,
                                         args.inject_after_step, args.inject_seed, args.num_boxes)
    except ValueError as e:
        sys.exit(str(e))
    os.makedirs(args.out_dir, exist_ok=True)
    config = {k: getattr(args, k) for k in ("dataset", "mode", "model_name_or_path", "cutoff_len", "diffusion_steps",
                                            "logits_temp", "dtype", "corrupt_share", "seed", "limit")}
    if args.inject_after_step is not None:  # only then, so earlier results folders keep matching
        config.update(inject_after_step=args.inject_after_step, inject_seed=args.inject_seed)
    config["checkpoint_dir"] = os.path.abspath(args.checkpoint_dir) if use_model else None
    config_path = os.path.join(args.out_dir, "loop_config.json")
    if os.path.exists(config_path):
        def same_place(c):  # one folder can be reached as /home/... and /orcd/...: compare where it really is
            c = dict(c)
            if c.get("checkpoint_dir"):
                c["checkpoint_dir"] = os.path.realpath(c["checkpoint_dir"])
            return c
        stored = json.load(open(config_path))
        if same_place(stored) != same_place(config):
            diff = sorted(k for k in set(stored) | set(config) if same_place(stored).get(k) != same_place(config).get(k))
            sys.exit(f"{args.out_dir} holds results for a different setup ({config_path}; differs in {diff}); "
                     "use another --out_dir.")
        config = stored  # keep the stored spelling, so the GPT-2 job's check of this file still matches
    write_json(config_path, config)

    loaded = {}

    def generate(model_rows):  # the model is only loaded if something is left to decode
        if "fn" not in loaded:
            loaded["fn"] = load_generator(args.llamafactory_dir, args.checkpoint_dir, args.cutoff_len,
                                          diffusion_steps=args.diffusion_steps, logits_temp=args.logits_temp,
                                          dtype=args.dtype, model_name_or_path=args.model_name_or_path)
        return loaded["fn"](model_rows)

    batch_items = max(1, args.batch_size // args.num_boxes) if args.mode == "tracker" else args.batch_size
    records = run_loop(trajectories, make_predict(args.mode, generate, args.num_boxes),
                       os.path.join(args.out_dir, "steps.jsonl"), batch_items, args.num_boxes)
    tf_states, tf_note = teacher_forced_states(args.teacher_forced_dir, config, trajectories, args.num_boxes)
    if tf_states is not None and not tf_states:
        tf_states, tf_note = None, f"{args.teacher_forced_dir} has no predictions for these steps"
    metrics = {**config, **summarize(trajectories, records, tf_states, args.num_boxes)}
    write_json(os.path.join(args.out_dir, "metrics.json"), metrics)
    report(metrics, config, tf_note)
    print(f"  -> {os.path.join(args.out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
