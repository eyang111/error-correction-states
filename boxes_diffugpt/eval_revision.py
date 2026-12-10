#!/usr/bin/env python
"""Revision experiment: draft a trajectory, receive a late fact, revise.

Episodes come from make_revision_data.py (rev_dev / rev_test). For each episode:
  1. Draft     DiffuGPT writes State 0..n from the uncertain start and the commands (no fact).
  2. Fact      the true contents of one box at one step (>= 1) are revealed; they always settle the uncertainty.
  3. Revision  one or more of --modes, all applied to the SAME draft:
       none        keep the draft (the floor)
       regenerate  pin the fact at its position in the output, re-blank everything else, refill
       fact_edit   pin the fact into the draft, then judge the draft through the fact: hide all of the draft's objects
                   at once and ask the model how likely each one is given only the input, the fact and the format.
                   Re-blank the objects below the threshold, keep the rest as context, refill. One method per
                   --fact_edit_thresholds value: fact_edit@0.5, fact_edit@0.9
       renoise     pin the fact into the draft, re-blank a random share of its objects (never the fact), keep the rest
                   as context, refill. One method per --renoise_shares value: renoise@25 ... renoise@100. The random
                   order is fixed per episode, so a smaller share's slots are a subset of a larger one's; 100 re-blanks
                   every object (regenerate with the format kept). The curve shows how much of its own draft the
                   model can keep while the fact still wins
       fact_in_input  (not in the default --modes) no pinning: append the observation to the INPUT as text, exactly
                   as rev_train_fact does ("... Observation: State k: Box j: ... ;"), and write the trajectory again.
                   The model was never trained with observations in its input, so this tests whether it can use one
                   simply by being told
       edit        the first edit (not in the default --modes): for each state, re-blank its object slots and ask the
                   model how likely each draft object is with the OTHER states visible; re-blank the slots below
                   --edit_threshold and refill, up to --edit_rounds times. Fails: a wrong but consistent draft vouches
                   for itself
Pinning works because every box sits at a fixed token position (see make_revision_data.py).
Results are resumable: a later run into the same --out_dir with a larger --limit or more --modes computes only the
methods an episode is missing (with a fresh draft, which is deterministic: a draft that came out different drops
that episode's earlier results, and they are recomputed the next time they are requested).

Another model (e.g. autoregressive GPT-2) is scored the same way with --predictions FILE: one JSON line per episode,
{"episode_id": ..., "draft": "<trajectory text>", "revised": {"<method>": "<trajectory text>", ...}}.
ar_revision.py (12_ar_revision.sh) writes that file for GPT-2: "none" (its draft), "forced" (keep the draft up to the
fact's box, write the fact, continue left to right), "filter@N" (sample up to N trajectories, keep the first that
agrees with the fact) and "fact_in_prompt" (a model trained on rev_train_fact, given instruction_with_fact). For AR,
"passes" counts the trajectories generated.

Metrics (metrics.json, printed): draft right / guessed the wrong world; per method: trajectory right, states before
the fact right, fixed (draft wrong -> right), broke (draft right -> wrong), fact kept, object slots changed, passes,
and the share of the draft's objects kept as context (not re-blanked; 0 for regenerate).
The go/no-go number is backward correction: among drafts that guessed the wrong world, how often every state before
the fact is right after revision.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

from boxes_common import (apply_attention_patch, build_batch, import_llamafactory, quiet_transformers, read_rows,
                          resolve_dataset_file, verify_loaded)
from eval_boxes import read_records, write_json

EMPTY = "-"
STATE_RE = re.compile(r"State (\d+):(.*?)(?=\s*State \d+:|$)", re.S)
BOX_RE = re.compile(r"Box (\d+):((?:\s+[^\s;]+)+?)\s*;")
MODES = ("none", "regenerate", "edit", "fact_edit", "renoise", "fact_in_input")


def expand_modes(modes, thresholds, shares):
    """--modes -> method names. fact_edit and renoise become one method per threshold / share (fact_edit@0.5,
    renoise@25), so each method's setting is part of its name and results stay resumable; fact_edit@0.7 or renoise@60
    can also be asked for directly."""
    out = []
    for mode in modes:
        base, _, param = mode.partition("@")
        if base not in MODES or (param and base not in ("fact_edit", "renoise")):
            raise ValueError(f"unknown mode {mode!r} (choose from {', '.join(MODES)})")
        if base not in ("fact_edit", "renoise"):
            out.append(base)
            continue
        for value in ([float(param)] if param else thresholds if base == "fact_edit" else shares):
            if (base == "fact_edit" and not 0 < value < 1) or (base == "renoise" and not 0 < value <= 100):
                raise ValueError(f"{base} needs a {'probability in (0, 1)' if base == 'fact_edit' else 'percent in (0, 100]'}, got {value:g}")
            out.append(f"{base}@{value:g}")
    return list(dict.fromkeys(out))


def method_key(name):
    """Report order: none, regenerate, edit, fact_edit@..., renoise@... (by setting), then any other model's methods."""
    base, _, param = name.partition("@")
    try:
        value = float(param)
    except ValueError:
        value = -1.0
    return {"none": 0, "regenerate": 1, "edit": 2, "fact_edit": 3, "renoise": 4, "fact_in_input": 5}.get(base, 6), \
        base, value


def parse_trajectory(text):
    """'State 0: Box 0: a b - ; Box 1: ...' -> {0: {0: frozenset({'a', 'b'}), 1: ...}, 1: ...}"""
    states = {}
    for m in STATE_RE.finditer(text):
        boxes = {int(b.group(1)): frozenset(x for x in b.group(2).split() if x != EMPTY)
                 for b in BOX_RE.finditer(m.group(2))}
        states.setdefault(int(m.group(1)), boxes)
    return states


# ------------------------------------------------------------------------------------------------- scoring
def score_episode(row, draft, revised):
    truth, other = parse_trajectory(row["output"]), parse_trajectory(row["other_world_output"])
    steps, k, box = sorted(truth), row["fact_step"], row["fact_box"]
    d = parse_trajectory(draft)
    rec = {"episode_id": row["episode_id"], "fact_step": k, "object_moved": row["object_moved"],
           "draft_right": all(d.get(t) == truth[t] for t in steps),
           "draft_wrong_world": all(d.get(t) == other[t] for t in steps), "methods": {}}
    for method, text in revised.items():
        r = parse_trajectory(text)
        changed = sum(len(d.get(t, {}).get(j, frozenset()) ^ r.get(t, {}).get(j, frozenset()))
                      for t in steps for j in truth[t])
        rec["methods"][method] = {
            "right": all(r.get(t) == truth[t] for t in steps),
            "before_fact_right": all(r.get(t) == truth[t] for t in steps if t < k),
            "after_fact_right": all(r.get(t) == truth[t] for t in steps if t >= k),
            "fact_kept": r.get(k, {}).get(box) == truth[k][box],
            "slots_changed": changed,
        }
    return rec


def rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def summarize(recs):
    methods = sorted({m for r in recs for m in r["methods"]}, key=method_key)
    out = {"episodes": len(recs), "draft_right": rate(r["draft_right"] for r in recs),
           "draft_guessed_wrong_world": rate(r["draft_wrong_world"] for r in recs), "methods": {}}
    for m in methods:
        rs = [r for r in recs if m in r["methods"]]
        g = lambda key, sub=rs: rate(r["methods"][m][key] for r in sub)  # noqa: E731
        wrong_world = [r for r in rs if r["draft_wrong_world"]]
        kept = [1 - r["reblanked"][m] / r["object_slots"] for r in rs
                if m in r.get("reblanked", {}) and r.get("object_slots")]
        by_step = defaultdict(list)
        for r in rs:
            by_step[r["fact_step"]].append(r["methods"][m]["right"])
        out["methods"][m] = {
            "right": g("right"),
            "before_fact_right": g("before_fact_right"),
            "fixed": rate(r["methods"][m]["right"] for r in rs if not r["draft_right"]),
            "broke": rate(not r["methods"][m]["right"] for r in rs if r["draft_right"]),
            "backward_correction": rate(r["methods"][m]["before_fact_right"] for r in wrong_world),
            "backward_correction_n": len(wrong_world),
            "fact_kept": g("fact_kept"),
            "slots_changed": sum(r["methods"][m]["slots_changed"] for r in rs) / len(rs),
            "passes_per_episode": rate(r.get("passes", {}).get(m, 0) for r in rs),
            "draft_kept": 0.0 if m == "regenerate" else rate(kept),
            "right_by_fact_step": {str(k): rate(v) for k, v in sorted(by_step.items())},
            "right_object_moved": rate(r["methods"][m]["right"] for r in rs if r["object_moved"]),
            "right_object_not_moved": rate(r["methods"][m]["right"] for r in rs if not r["object_moved"]),
        }
    return out


def fmt(x):
    return "  -  " if x is None else f"{x:.3f}"


def report(m, config):
    print(f"\nrevision | {config['dataset']} | {m['episodes']} episodes | {config.get('source')}")
    print(f"  draft: whole trajectory right {fmt(m['draft_right'])}   "
          f"guessed the wrong world (otherwise right) {fmt(m['draft_guessed_wrong_world'])}")
    print("  method          right   before fact   fixed (draft wrong)   broke (draft right)   fact kept   "
          "slots changed   passes")
    for name, r in m["methods"].items():
        print(f"  {name:<14} {fmt(r['right'])}      {fmt(r['before_fact_right'])}            {fmt(r['fixed'])}"
              f"                 {fmt(r['broke'])}           {fmt(r['fact_kept'])}      {r['slots_changed']:6.2f}"
              f"       {fmt(r['passes_per_episode']) if r['passes_per_episode'] else '  -  '}")
    kept = {name: r["draft_kept"] for name, r in m["methods"].items() if r.get("draft_kept") is not None}
    if kept:
        print("  share of the draft's objects kept as context (not re-blanked): "
              + "  ".join(f"{name} {fmt(v)}" for name, v in kept.items()))
    print("  go/no-go, backward correction (drafts that guessed the wrong world; all states before the fact right "
          "after revision):")
    for name, r in m["methods"].items():
        print(f"    {name:<14} {fmt(r['backward_correction'])}  (n={r['backward_correction_n']})")
    for name, r in m["methods"].items():
        steps = "  ".join(f"step {k}: {fmt(v)}" for k, v in r["right_by_fact_step"].items())
        print(f"  {name:<14} right by fact step: {steps} | object moved {fmt(r['right_object_moved'])}, "
              f"not moved {fmt(r['right_object_not_moved'])}")


# ------------------------------------------------------------------------------------------------- DiffuGPT
def load(args):
    import torch

    import_llamafactory(args.llamafactory_dir)
    apply_attention_patch()
    from llamafactory.hparams import get_infer_args
    from llamafactory.model import load_model, load_tokenizer
    from llamafactory.train.ddm import trainer as ddm_trainer

    ddm_trainer.print = lambda *a, **k: None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = args.dtype if args.dtype != "auto" else (
        "fp32" if device == "cpu" else ("bf16" if torch.cuda.is_bf16_supported() else "fp16"))
    model_args, data_args, ft_args, _ = get_infer_args(dict(
        model_name_or_path=args.model_name_or_path, checkpoint_dir=args.checkpoint_dir, stage="ddm-sft",
        finetuning_type="full", template="empty", cutoff_len=args.cutoff_len, shift=True,
        diffusion_steps=args.diffusion_steps, logits_temp=args.logits_temp))
    quiet_transformers()
    model_args.compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    model_args.device_map = {"": device}
    tok = load_tokenizer(model_args)["tokenizer"]
    model = load_model(tok, model_args, ft_args, is_trainable=False)
    quiet_transformers()
    problems = verify_loaded(model, args.checkpoint_dir)
    if problems:
        sys.exit("Checkpoint did not load cleanly:\n  " + "\n  ".join(problems))
    print(f"[revision] loaded {args.checkpoint_dir} on {device} ({dtype})", flush=True)
    return SimpleNamespace(torch=torch, model=model, tok=tok, data_args=data_args, ft=ft_args, T=ddm_trainer,
                           device=device)


def layout(ctx, rows, num_boxes, cap):
    """Token offsets of the fixed-length format, checked against every row's gold output."""
    enc = lambda s: ctx.tok.encode(s, add_special_tokens=False)  # noqa: E731
    box = lambda objs: " Box 0: " + " ".join(sorted(objs) + [EMPTY] * (cap - len(objs))) + " ;"  # noqa: E731
    header, empty, full = len(enc(" State 0:")), enc(box([])), enc(box(["book", "car", "paper"]))
    slots = [i for i, (a, b) in enumerate(zip(empty, full)) if a != b]
    assert len(empty) == len(full) and len(slots) == cap and slots == list(range(slots[0], slots[0] + cap))
    lay = SimpleNamespace(header=header, box=len(empty), slot0=slots[0], cap=cap, num_boxes=num_boxes)
    lay.state = header + num_boxes * lay.box
    for r in rows:
        ids = enc(r["output"])
        n_states = len(parse_trajectory(r["output"]))
        assert len(ids) == n_states * lay.state, f"{r['episode_id']}: output is not in the fixed-length format"
        assert ids[fact_offset(lay, r):fact_offset(lay, r) + lay.box] == enc(r["fact_slots"]), r["episode_id"]
    return lay


def fact_offset(lay, row):
    return row["fact_step"] * lay.state + lay.header + row["fact_box"] * lay.box


def slot_offsets(lay, t):
    return [t * lay.state + lay.header + j * lay.box + lay.slot0 + s
            for j in range(lay.num_boxes) for s in range(lay.cap)]


def sample(ctx, input_ids, src_mask):
    with ctx.torch.no_grad():
        x0 = ctx.T.generate_samples(ctx.model, ctx.ft, ctx.tok, {"input_ids": input_ids, "src_mask": src_mask},
                                    eval=True, gsm=True)
    return ctx.torch.cat([input_ids[:, :1], x0.cpu()], dim=1)  # [:, p] is the token at position p


def logprob_of_current(ctx, x, masked, chunk):
    """For rows x [R, L] with `masked` [R, L] positions set to [MASK]: log p(original token) at those positions."""
    torch = ctx.torch
    out = torch.zeros(x.shape)
    for i in range(0, x.size(0), chunk):
        xs, ms = x[i:i + chunk], masked[i:i + chunk]
        inp = xs.masked_fill(ms, ctx.tok.mask_token_id).to(ctx.device)
        dtype = ctx.model.get_embeds(inp[:, :1]).dtype
        attn = ctx.T.get_anneal_attn_mask(inp.size(1), inp.size(0), dtype=dtype, device=inp.device,
                                          attn_mask_ratio=1.0)
        with torch.no_grad():
            logits = ctx.model(inp, attention_mask=attn)
        rows, pos = ms.nonzero(as_tuple=True)
        picked = logits[rows.to(ctx.device), (pos - 1).to(ctx.device)].float() / ctx.ft.logits_temp  # shift=True
        lp = torch.log_softmax(picked, dim=-1).gather(1, xs[rows, pos][:, None].to(ctx.device)).squeeze(1)
        out[i + rows, pos] = lp.cpu()
    return out


def renoise_mask(slots, rows, share, seed):
    """Re-blank `share` percent of each episode's object slots (`slots` already excludes the fact), at random.

    The random order depends only on the seed and the episode, so a smaller share's slots are a subset of a larger
    one's, and results do not depend on batching."""
    blank = slots.new_zeros(slots.shape)
    for b, r in enumerate(rows):
        positions = slots[b].nonzero().squeeze(1).tolist()
        order = random.Random(f"{seed}:{r['episode_id']}").sample(positions, len(positions))
        blank[b, order[:round(share / 100 * len(positions))]] = True
    return blank


def run_batch(ctx, lay, rows, args, methods):
    """Draft each episode (returned as "none"), then revise that same draft with each of `methods`."""
    torch = ctx.torch
    base_ids, base_src = build_batch(rows, ctx.tok, ctx.data_args)
    starts = base_src.sum(1).tolist()  # first output position of each row
    n_states = len(parse_trajectory(rows[0]["output"]))
    out_len = n_states * lay.state
    steps = args.diffusion_steps
    draft = sample(ctx, base_ids, base_src)
    fact_pos = torch.zeros_like(base_src)
    pinned = base_ids.clone()
    slots = torch.zeros_like(base_src)  # every object slot of the output except the fact's
    for b, r in enumerate(rows):
        off = starts[b] + fact_offset(lay, r)
        fact_ids = torch.tensor(ctx.tok.encode(r["fact_slots"], add_special_tokens=False))
        fact_pos[b, off:off + lay.box] = True
        pinned[b, off:off + lay.box] = fact_ids
        slots[b, [starts[b] + o for t in range(n_states) for o in slot_offsets(lay, t)]] = True
    slots &= ~fact_pos
    pinned_draft = torch.where(fact_pos, pinned, draft)  # the draft with the fact written in at its position

    def text(seq, b):
        return ctx.tok.decode(seq[b, starts[b]:starts[b] + out_len].tolist(), skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)

    revised, passes, reblanked = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for b in range(len(rows)):
        revised[b]["none"], passes[b]["none"] = text(draft, b), 0

    def refill(blank, method, scoring_passes=0):
        """Re-blank `blank` in the pinned draft, refill it with everything else kept as context, record `method`."""
        filled = sample(ctx, pinned_draft, ~blank) if blank.any() else pinned_draft
        for b in range(len(rows)):
            n = int(blank[b].sum())
            revised[b][method] = text(filled, b)
            passes[b][method] = scoring_passes + (steps if n else 0)
            reblanked[b][method] = n

    if "regenerate" in methods:
        regen = sample(ctx, pinned, base_src | fact_pos)
        for b in range(len(rows)):
            revised[b]["regenerate"], passes[b]["regenerate"] = text(regen, b), steps

    if "fact_in_input" in methods:  # the observation appended to the input, as text; the model never saw this in training
        f_ids, f_src = build_batch([{**r, "instruction": r["instruction_with_fact"]} for r in rows], ctx.tok,
                                   ctx.data_args)
        f_starts = f_src.sum(1).tolist()
        written = sample(ctx, f_ids, f_src)
        for b in range(len(rows)):
            revised[b]["fact_in_input"] = ctx.tok.decode(written[b, f_starts[b]:f_starts[b] + out_len].tolist(),
                                                         skip_special_tokens=False, clean_up_tokenization_spaces=False)
            passes[b]["fact_in_input"] = steps

    judged = [m for m in methods if m.startswith("fact_edit@")]
    if judged:
        # every draft object hidden at once: each is judged from the input, the fact and the format alone
        lp = logprob_of_current(ctx, pinned_draft, slots, args.score_chunk)
        for m in judged:
            refill(slots & (lp < math.log(float(m.split("@")[1]))), m, scoring_passes=1)

    for m in methods:
        if m.startswith("renoise@"):
            refill(renoise_mask(slots, rows, float(m.split("@")[1]), args.renoise_seed), m)

    if "edit" in methods:
        cur = pinned_draft
        used = [0] * len(rows)
        active = set(range(len(rows)))  # an episode with nothing below the threshold is settled: it cannot change
        for _ in range(args.edit_rounds):
            xs, ms, owner = [], [], []
            for b in sorted(active):
                for t in range(n_states):
                    m = torch.zeros(cur.size(1), dtype=torch.bool)
                    m[[starts[b] + o for o in slot_offsets(lay, t)]] = True
                    m &= ~fact_pos[b]
                    xs.append(cur[b])
                    ms.append(m)
                    owner.append(b)
            if not owner:
                break
            lp = logprob_of_current(ctx, torch.stack(xs), torch.stack(ms), args.score_chunk)
            low = torch.zeros_like(base_src)
            for i, b in enumerate(owner):
                low[b] |= ms[i] & (lp[i] < math.log(args.edit_threshold))
            for b in active:
                used[b] += n_states
            active = {b for b in active if low[b].any()}
            if not active:
                break
            filled = sample(ctx, cur, ~low)
            for b in range(len(rows)):
                n_low = int(low[b].sum())
                reblanked[b]["edit"] = reblanked[b].get("edit", 0) + n_low
                if n_low:
                    used[b] += steps
            cur = filled
        for b in range(len(rows)):
            revised[b]["edit"], passes[b]["edit"] = text(cur, b), used[b]
            reblanked[b].setdefault("edit", 0)

    return [{"episode_id": r["episode_id"], "draft": text(draft, b), "revised": dict(revised[b]),
             "passes": dict(passes[b]), "reblanked": dict(reblanked[b]), "object_slots": int(slots[b].sum())}
            for b, r in enumerate(rows)]


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llamafactory_dir", required=True)
    ap.add_argument("--dataset", default="rev_dev")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--predictions", help="score another model's JSONL predictions instead of running DiffuGPT")
    ap.add_argument("--checkpoint_dir")
    ap.add_argument("--cutoff_len", type=int, help="the revision training value (480)")
    ap.add_argument("--model_name_or_path", default="gpt2-medium")
    ap.add_argument("--diffusion_steps", type=int, default=64)
    ap.add_argument("--logits_temp", type=float, default=0.98)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--modes", default="none,regenerate,fact_edit,renoise",
                    help="any of none, regenerate, fact_edit, renoise, edit (fact_edit and renoise run one method per "
                         "--fact_edit_thresholds / --renoise_shares value; fact_edit@0.7 or renoise@60 run just one)")
    ap.add_argument("--fact_edit_thresholds", default="0.5,0.9",
                    help="fact_edit: re-blank draft objects whose probability given only the input and the fact is "
                         "below this")
    ap.add_argument("--renoise_shares", default="25,50,75,90,100",
                    help="renoise: percent of the draft's objects re-blanked at random")
    ap.add_argument("--renoise_seed", type=int, default=0)
    ap.add_argument("--edit_threshold", type=float, default=0.5, help="edit: re-blank draft objects below this")
    ap.add_argument("--edit_rounds", type=int, default=3, help="edit: most score-and-refill rounds per episode")
    ap.add_argument("--batch_size", type=int, default=16, help="episodes per batch")
    ap.add_argument("--score_chunk", type=int, default=16, help="rows per forward pass when scoring edits")
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes")
    ap.add_argument("--num_boxes", type=int, default=7)
    ap.add_argument("--max_items", type=int, default=3)
    args = ap.parse_args()
    try:
        args.methods = expand_modes([m.strip() for m in args.modes.split(",") if m.strip()],
                                    [float(x) for x in args.fact_edit_thresholds.split(",") if x.strip()],
                                    [float(x) for x in args.renoise_shares.split(",") if x.strip()])
    except ValueError as e:
        sys.exit(f"--modes: {e}")

    rows = read_rows(resolve_dataset_file(args.llamafactory_dir, args.dataset))[:args.limit]
    by_id = {r["episode_id"]: r for r in rows}
    os.makedirs(args.out_dir, exist_ok=True)

    if args.predictions:
        preds = [p for p in read_records(args.predictions) if p["episode_id"] in by_id]
        missing = len(by_id) - len(preds)
        if missing:
            print(f"WARNING: {missing} episodes have no prediction; scoring the {len(preds)} that do")
        recs = []
        for p in preds:
            revised = p["revised"] if isinstance(p["revised"], dict) else {"revised": p["revised"]}
            rec = score_episode(by_id[p["episode_id"]], p["draft"], revised)
            rec["passes"] = p.get("passes", {})
            recs.append(rec)
        config = {"dataset": args.dataset, "source": os.path.abspath(args.predictions)}
    else:
        if not (args.checkpoint_dir and args.cutoff_len):
            sys.exit("--checkpoint_dir and --cutoff_len are required unless --predictions is given")
        # --limit and --modes are left out on purpose: each episode's results do not depend on them, and the
        # fact_edit threshold and renoise share are part of those methods' names
        config = {k: getattr(args, k) for k in ("dataset", "model_name_or_path", "cutoff_len", "diffusion_steps",
                                                "logits_temp", "dtype", "edit_threshold", "edit_rounds",
                                                "renoise_seed")}
        config["source"] = os.path.abspath(args.checkpoint_dir)
        cfg_path = os.path.join(args.out_dir, "eval_config.json")
        if os.path.exists(cfg_path):
            stored = json.load(open(cfg_path))
            stored.setdefault("renoise_seed", config["renoise_seed"])  # a folder from before renoise existed
            if stored != config:
                sys.exit(f"{args.out_dir} holds results for a different setup ({cfg_path}); use another --out_dir.")
        write_json(cfg_path, config)
        path = os.path.join(args.out_dir, "episodes.jsonl")
        done = {r["episode_id"]: r for r in read_records(path)} if os.path.exists(path) else {}  # last line wins

        def missing(r):
            have = done.get(r["episode_id"], {}).get("revised", {})
            return [m for m in args.methods if m not in have]

        todo = [r for r in rows if missing(r)]
        print(f"[revision] {len(rows)} episodes, {len(rows) - len(todo)} already done; methods: "
              f"{', '.join(args.methods)}", flush=True)
        if todo:
            ctx = load(args)
            lay = layout(ctx, rows, args.num_boxes, args.max_items)
            start = time.time()
            with open(path, "a") as f:
                for i in range(0, len(todo), args.batch_size):
                    batch = todo[i:i + args.batch_size]
                    needed = [m for m in args.methods if any(m in missing(r) for r in batch)]
                    if i == 0:
                        print(f"[revision] computing for {len(todo)} episodes: {', '.join(needed)}", flush=True)
                    for rec in run_batch(ctx, lay, batch, args, needed):
                        old = done.get(rec["episode_id"])
                        if old and old["draft"] == rec["draft"]:  # same draft: keep the methods run earlier
                            rec = {**old, **rec, "revised": {**old["revised"], **rec["revised"]},
                                   "passes": {**old["passes"], **rec["passes"]},
                                   "reblanked": {**old.get("reblanked", {}), **rec["reblanked"]}}
                        f.write(json.dumps(rec) + "\n")
                        done[rec["episode_id"]] = rec
                    f.flush()
                    n = min(i + args.batch_size, len(todo))
                    print(f"[revision] {n}/{len(todo)} episodes ({n / (time.time() - start):.2f}/s)", flush=True)
        recs = []
        for r in rows:
            out = done[r["episode_id"]]
            rec = score_episode(r, out["draft"], {m: out["revised"][m] for m in args.methods if m in out["revised"]})
            rec["passes"] = out["passes"]
            rec["reblanked"] = dict(out.get("reblanked", {}))
            if "edit" not in rec["reblanked"] and "edit_reblanked_slots" in out:  # records from before "reblanked"
                rec["reblanked"]["edit"] = out["edit_reblanked_slots"]
            rec["object_slots"] = out.get("object_slots") or (
                len(parse_trajectory(r["output"])) * args.num_boxes * args.max_items - args.max_items)
            recs.append(rec)

    metrics = {**config, **summarize(recs)}
    write_json(os.path.join(args.out_dir, "metrics.json"), metrics)
    report(metrics, config)
    print(f"  -> {os.path.join(args.out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
