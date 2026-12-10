#!/usr/bin/env bash
#SBATCH --job-name=ar-closed-loop
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=ar-closed-loop-%j.log

set -e
cd "$SLURM_SUBMIT_DIR"
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${AR_ENV:-gpt2-boxes}"
source ./env.sh
python -u - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager
import fcntl

import closed_loop as loop
from boxes_common import parse_state, read_rows, resolve_dataset_file
from eval_boxes import write_json


def read(path):
    return json.loads(path.read_text())


def generate_with_gpt2(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ar_correction import decode

    if not torch.cuda.is_available():
        raise SystemExit("The job needs the requested GPU.")
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).to("cuda")
    # Use the same decoder as the direct AR experiment. Only prompts go into generate.
    def generate(rows):
        queries = [{"qid": i, "instruction": r["instruction"]} for i, r in enumerate(rows)]
        with open(os.devnull, "w") as sink:
            result = decode(model, tok, queries, len(queries), 160, sink)
        return [result[i]["pred"] for i in range(len(queries))], [False] * len(queries)
    return generate


def score(trajectories, generate, out, batch_size, num_boxes):
    predict = loop.make_predict("direct", generate, num_boxes)
    records = loop.run_loop(trajectories, predict, str(out / "steps.jsonl"), batch_size, num_boxes)
    # An actual matched teacher-forced control: give the *same* selected candidates
    # to the same checkpoint and replace only the previous state with ground truth.
    tf = {}
    selected = [(t["sample_id"], s) for t in trajectories for s in t["steps"]]
    for i in range(0, len(selected), batch_size):
        batch = selected[i:i + batch_size]
        answers = predict([(parse_state(s["row"]["prev_state"], num_boxes), s["row"]) for _, s in batch])
        for (sid, s), (written, _, _) in zip(batch, answers):
            tf[(sid, s["step"])] = (written if written is not None
                                    else parse_state(s["row"]["candidate"], num_boxes))
    return loop.summarize(trajectories, records, tf, num_boxes)


@contextmanager
def own_output(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another AR job is writing to {out}")
        yield


def main():
    work = Path(os.environ["WORK"])
    default = work / "eval/closed_loop/boxes_corr_dev/diffugpt-m-correction-action50-retry-direct"
    diff = Path(os.environ.get("DIFF_LOOP_DIR", default)).resolve()
    cfg = read(diff / "loop_config.json")
    if cfg["mode"] != "direct":
        raise SystemExit("Expected a DiffuGPT direct-mode run.")
    ckpt = Path(os.environ.get("AR_ACTION50_CKPT", "runs/gpt2-correction-action50/checkpoint")).resolve()
    if not (ckpt / "config.json").is_file():
        raise SystemExit(f"No action50 correction checkpoint at {ckpt}. Set AR_ACTION50_CKPT to its path.")
    src = Path(resolve_dataset_file(os.environ["LF_DIR"], cfg["dataset"])).resolve()
    rows = read_rows(src)
    # The DiffuGPT run's planted-error setting, if any, so both models get exactly the same errors.
    inject = {k: cfg[k] for k in ("inject_after_step", "inject_seed") if k in cfg}
    trajectories = loop.load_trajectories(rows, cfg["corrupt_share"], cfg["seed"], cfg["limit"],
                                          inject.get("inject_after_step"), inject.get("inject_seed", 0), 7)
    # Check the saved diff run's selected candidates when records are available.
    chosen = {(t["sample_id"], s["step"]): s for t in trajectories for s in t["steps"]}
    if (diff / "metrics.json").is_file():
        with (diff / "steps.jsonl").open() as f:
            saved = [json.loads(line) for line in f]
        if {(r["sample_id"], r["step"]) for r in saved} != set(chosen):
            raise SystemExit("Diffusion step IDs differ from the registered split.")
        for r in saved:
            s = chosen[(r["sample_id"], r["step"])]
            if r["candidate_true"] != (not s["corrupt"]) or r["error_kind"] != s["row"]["error_kind"]:
                raise SystemExit("Candidate choices differ from the diffusion run.")
    out = diff.parent / (diff.name + "-ar-comparison")
    config = {k: cfg[k] for k in ("dataset", "mode", "seed", "limit", "corrupt_share")}
    config.update(model="GPT-2 medium", checkpoint_dir=str(ckpt), max_new_tokens=160,
                  data_path=str(src), data_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                  batch_size=32, num_boxes=7, **inject)
    print(f"Data: {src}\nAR checkpoint: {ckpt}\n{len(trajectories)} trajectories; "
          f"{len(chosen)} steps; corrupt_share={cfg['corrupt_share']}; seed={cfg['seed']}\nOutput: {out}")
    with own_output(out):
        guard = out / "loop_config.json"
        if guard.exists() and read(guard) != config:
            raise SystemExit(f"Existing AR output uses different settings at {out}")
        write_json(str(guard), config)
        result = out / "metrics.json"
        if not result.exists():
            metrics = score(trajectories, generate_with_gpt2(ckpt), out, 32, 7)
            write_json(str(result), {**config, **metrics})
        ar = read(result)
    if not (diff / "metrics.json").exists():
        print("AR complete. Run this job again after diffusion finishes to print the comparison.")
        return
    d = read(diff / "metrics.json")
    print("\nMetric                              DiffuGPT     GPT-2 AR")
    for key in ("teacher_forced_state_accuracy", "state_accuracy_all_steps", "final_state_accuracy",
                "all_states_right", "fallback_rate"):
        print(f"{key:<34} {loop.fmt(d.get(key)):>8} {loop.fmt(ar[key]):>11}")
    for name, m in [("DiffuGPT", d), ("GPT-2 AR", ar)]:
        rec = m["after_a_wrong_state_recovers"]
        print(f"{name}: recovery={loop.fmt(rec['all'])} over {rec['n']} steps following a wrong state")
    print("\nStep   DiffuGPT state accuracy   GPT-2 AR state accuracy")
    for a, b in zip(d["by_step"], ar["by_step"], strict=True):
        print(f"{a['step']:>4}   {a['state_right']:>23.2%}   {b['state_right']:>23.2%}")
    if "injection" in d and "injection" in ar:
        di, ai = d["injection"], ar["injection"]
        print(f"\nPlanted error after step {di['after_step']} in every trajectory ({di['n']} each)")
        print("Metric                                   DiffuGPT     GPT-2 AR")
        for key in ("ever_recovered", "right_at_last_step", "steps_to_first_recovery",
                    "first_step_right_true_candidate", "first_step_right_corrupted_candidate"):
            print(f"{key:<38} {loop.fmt(di[key]):>9} {loop.fmt(ai[key]):>11}")
        print("\nSteps after the error   DiffuGPT right   GPT-2 AR right")
        for i, (a, b) in enumerate(zip(di["right_k_steps_after"], ai["right_k_steps_after"], strict=True), 1):
            print(f"{i:>21}   {a:>14.2%}   {b:>14.2%}")
        print("\nBy error kind: recovered at some point (DiffuGPT / GPT-2 AR)")
        for kind in di["by_kind"]:
            print(f"  {kind:<7} {loop.fmt(di['by_kind'][kind]['ever_recovered'])} / "
                  f"{loop.fmt(ai['by_kind'][kind]['ever_recovered'])}   (n={di['by_kind'][kind]['n']})")


if __name__ == "__main__":
    main()
PY
