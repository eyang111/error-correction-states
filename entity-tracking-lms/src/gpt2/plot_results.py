"""
Plot GPT-2 results on the boxes data, optionally next to the released T5 outputs.

Every model is re-scored with src/evaluation/compute_metrics.py on the same test
examples. If runs cover different numbers of examples (e.g. a 7,000-example short
run vs. the full 90,090), all models are cut to the smallest common prefix.

Figures (PNG + PDF) written to --output_dir:
  accuracy_by_numops    Paper-style (Kim & Schuster Fig. 2/6): accuracy vs. number of
                        operations affecting the box, split into boxes whose contents
                        changed vs. match the initial description, with 95% Wilson CIs.
  overall_accuracy      Example accuracy, state accuracy, changed, unchanged per model.
  training_curves       Training loss and dev exact match vs. step, for each run with a
                        train.log / dev_history.json.
plus plot_data.csv / overall.csv with every plotted number (a table view of the charts).

Example:
    python3 src/gpt2/plot_results.py \
        --run "GPT-2=outputs/gpt2_boxes_nso_exp2_max3" \
        --t5_dir model-outputs/model-outputs/t5_boxes_nso_exp2_max3 \
        --test_file data/boxes-dataset-v1/t5_boxes_nso_exp2_max3/test-t5.jsonl \
        --output_dir outputs/plots
"""

import argparse
import json
import math
import os
import re
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import evaluation_module  # noqa: E402

# Reference categorical palette, first slots in fixed order (validated all-pairs for 3
# series, light mode). Colors follow the model, never its rank.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
MARKERS = ["o", "s", "^"]  # secondary encoding so identity isn't color-alone

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "text.color": TEXT_PRIMARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 6,
})


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def count_rows(tsv):
    with open(tsv, encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # header


def score(tsv, gold, n, tmp):
    """Score the first n examples of a prediction TSV with compute_metrics.py."""
    cm = evaluation_module()
    t, g = os.path.join(tmp, "pred.tsv"), os.path.join(tmp, "gold.jsonl")
    with open(tsv, encoding="utf-8") as fin, open(t, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i > n:
                break
            fout.write(line)
    with open(gold, encoding="utf-8") as fin, open(g, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= n:
                break
            fout.write(line)
    return cm.compute_metrics(t, gold_file_path=g)


def by_numops(res, label, min_count):
    rows = []
    for eq, panel in [(0, "changed"), (1, "unchanged")]:
        sub = res[res.eq_initial == eq]
        for k, grp in sub.groupby("numops_local"):
            n, c = len(grp), int(grp.correct.sum())
            if n < min_count:
                continue
            lo, hi = wilson(c, n)
            rows.append({"model": label, "panel": panel, "numops": int(k), "n": n,
                         "correct": c, "accuracy": c / n, "ci_low": lo, "ci_high": hi})
    return rows


def finish(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir}/{name}.png/.pdf")


def plot_numops(df, models, out_dir, n_examples):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    titles = {"changed": "Contents changed from the initial description",
              "unchanged": "Contents match the initial description"}
    for ax, panel in zip(axes, ["changed", "unchanged"]):
        for i, m in enumerate(models):
            d = df[(df.model == m) & (df.panel == panel)].sort_values("numops")
            if d.empty:
                continue
            last = d.iloc[-1]
            # reindex over every x so lines break at missing bins instead of bridging them
            d = d.set_index("numops").reindex(range(0, int(last.numops) + 1)).reset_index()
            ax.fill_between(d.numops, d.ci_low, d.ci_high, color=SERIES[i], alpha=0.12, lw=0)
            ax.plot(d.numops, d.accuracy, color=SERIES[i], marker=MARKERS[i], label=m,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(m, (last.numops, last.accuracy), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY)
        ax.set_title(titles[panel], loc="left")
        ax.set_xlabel("Number of operations affecting the box")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks(range(0, 8))
        ax.set_xlim(-0.3, 8.2)
    axes[0].set_ylabel("Accuracy")
    fig.suptitle(f"Entity-tracking accuracy by number of operations "
                 f"({n_examples:,} test examples; bands = 95% CI)", x=0.06, ha="left",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, 0.0))
    finish(fig, out_dir, "accuracy_by_numops")


def plot_overall(ov, models, out_dir):
    metrics = [("example_accuracy", "Example"), ("state_accuracy", "State (all 7 boxes)"),
               ("changed", "Contents changed"), ("unchanged", "Contents unchanged")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        r = ov[ov.model == m].iloc[0]
        xs = [j + (i - (len(models) - 1) / 2) * w for j in range(len(metrics))]
        vals = [r[k] for k, _ in metrics]
        ax.bar(xs, vals, width=w - 0.02, color=SERIES[i], label=m, edgecolor=SURFACE, linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([l for _, l in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Overall accuracy", loc="left")
    fig.tight_layout()
    finish(fig, out_dir, "overall_accuracy")


def plot_training(runs, out_dir):
    curves = []
    for i, (label, d) in enumerate(runs):
        loss, dev = [], []
        log = os.path.join(d, "train.log")
        if os.path.exists(log):
            loss = [(int(s), float(l)) for s, l in
                    re.findall(r"\[step (\d+)/\d+\] loss=([\d.]+)", open(log, encoding="utf-8").read())]
        hist = os.path.join(d, "dev_history.json")
        if os.path.exists(hist):
            dev = [(r["step"], r["dev_exact_match"]) for r in json.load(open(hist))["history"]]
        if loss or dev:
            curves.append((i, label, loss, dev))
    if not curves:
        print("no train.log / dev_history.json found; skipping training curves")
        return
    # two charts, one scale each (no dual axis)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, label, loss, dev in curves:
        if loss:
            a1.plot(*zip(*loss), color=SERIES[i], label=label)
        if dev:
            a2.plot(*zip(*dev), color=SERIES[i], marker=MARKERS[i], label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            s, v = dev[-1]
            a2.annotate(f"{v:.3f}", (s, v), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT_PRIMARY)
    a1.set_title("Training loss (target tokens)", loc="left")
    a1.set_xlabel("Optimizer step")
    a2.set_title("Dev exact match", loc="left")
    a2.set_xlabel("Optimizer step")
    a2.set_ylim(0, 1.05)
    if len(curves) > 1:
        a2.legend(loc="lower right")
    fig.tight_layout()
    finish(fig, out_dir, "training_curves")


def main():
    p = argparse.ArgumentParser("Plot GPT-2 results on the boxes data.")
    p.add_argument("--run", action="append", required=True,
                   help="LABEL=DIR with test_predictions.tsv (repeatable, up to 3 models in total).")
    p.add_argument("--test_file", required=True, help="Gold test jsonl (the full file).")
    p.add_argument("--t5_dir", default=None,
                   help="Extracted model-outputs/.../t5_boxes_nso_exp2_max3 to add the T5 reference.")
    p.add_argument("--t5_variants", default="t5",
                   help="Comma-separated T5 subfolders to include, e.g. 't5,t5-random-init'.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--min_count", type=int, default=5,
                   help="Hide numops bins with fewer examples than this (CIs are meaningless).")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    runs = [tuple(r.split("=", 1)) for r in args.run]
    sources = [(label, os.path.join(d, "test_predictions.tsv")) for label, d in runs]
    if args.t5_dir:
        names = {"t5": "T5-base (paper)", "t5-random-init": "T5 random init (paper)"}
        for v in args.t5_variants.split(","):
            sources.append((names.get(v, v), os.path.join(args.t5_dir, v, "test_predictions.tsv")))
    if len(sources) > len(SERIES):
        sys.exit(f"at most {len(SERIES)} models per plot (got {len(sources)})")

    n = min(count_rows(s) for _, s in sources)
    n -= n % 7  # keep whole box states
    print(f"scoring {len(sources)} models on the first {n:,} test examples")

    numops_rows, overall_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for label, tsv in sources:
            res, states = score(tsv, args.test_file, n, tmp)
            numops_rows += by_numops(res, label, args.min_count)
            overall_rows.append({
                "model": label, "n_examples": len(res),
                "example_accuracy": res.correct.mean(),
                "state_accuracy": states.correct.mean(),
                "changed": res[res.eq_initial == 0].correct.mean(),
                "unchanged": res[res.eq_initial == 1].correct.mean(),
            })
            print(f"  {label}: example acc {overall_rows[-1]['example_accuracy']:.4f}")

    models = [label for label, _ in sources]
    df, ov = pd.DataFrame(numops_rows), pd.DataFrame(overall_rows)
    df.to_csv(os.path.join(args.output_dir, "plot_data.csv"), index=False)
    ov.to_csv(os.path.join(args.output_dir, "overall.csv"), index=False)
    plot_numops(df, models, args.output_dir, n)
    plot_overall(ov, models, args.output_dir)
    plot_training(runs, args.output_dir)


if __name__ == "__main__":
    main()
