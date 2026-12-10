"""
Fine-tune GPT-2 (autoregressive baseline) on the boxes entity-tracking data.

Each example is `prompt + target` where the prompt is the box description,
the operations, and the queried box ("... Box 3"), and the target is the box
contents (" contains the X and the Y." + <eos>). Cross-entropy loss is computed
only on target tokens. The checkpoint with the best dev exact match is saved
to <output_dir>/best.

Example:
    python src/gpt2/train_gpt2.py \
        --train_file data/boxes-dataset-v1/t5_boxes_nso_exp2_max3/train-t5.jsonl \
        --dev_file   data/boxes-dataset-v1/t5_boxes_nso_exp2_max3/dev-t5.jsonl \
        --output_dir outputs/gpt2_boxes_nso_exp2_max3
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, AutoConfig,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boxes_data import load_examples  # noqa: E402
from common import exact_match, generate_predictions, get_device, set_seed  # noqa: E402


class BoxesLMDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length):
        self.items = []
        n_truncated = 0
        for ex in examples:
            p = tokenizer(ex.prompt)["input_ids"]
            t = tokenizer(ex.target)["input_ids"] + [tokenizer.eos_token_id]
            ids = p + t
            labels = [-100] * len(p) + t
            if len(ids) > max_length:
                # never happens for the released splits (~300 tokens max),
                # but keep the target intact if it does: truncate from the left
                n_truncated += 1
                ids, labels = ids[-max_length:], labels[-max_length:]
            self.items.append((ids, labels))
        if n_truncated:
            print(f"WARNING: left-truncated {n_truncated} examples to {max_length} tokens")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id):
    def collate(batch):
        L = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            labels[i, :len(lab)] = torch.tensor(lab)
            attn[i, :len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
    return collate


# GPT-2 sizes from Ye et al. (2025), Table 5 ("Tiny"/"Base"/"Medium"); used with --random_init.
ARCH_PRESETS = {
    "tiny": dict(n_layer=3, n_head=12, n_embd=384),
    "base": dict(n_layer=12, n_head=12, n_embd=768),     # = GPT-2 small (gpt2)
    "medium": dict(n_layer=24, n_head=16, n_embd=1024),  # = gpt2-medium
}


def parse_args():
    p = argparse.ArgumentParser("Fine-tune or train GPT-2 on the boxes data.")
    p.add_argument("--train_file", required=True)
    p.add_argument("--dev_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name", default="gpt2",
                   help="HF model id (gpt2, gpt2-medium, ...) or local path. With --random_init "
                        "only its tokenizer and base config are used.")
    p.add_argument("--random_init", action="store_true",
                   help="Train from randomly initialized weights.")
    p.add_argument("--arch", choices=sorted(ARCH_PRESETS), default=None,
                   help="With --random_init: model size preset (Ye et al. Table 5). "
                        "Default: the architecture of --model_name.")
    p.add_argument("--num_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1,
                   help="If > 0, overrides num_epochs.")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--eval_every", type=int, default=1000,
                   help="Evaluate on the dev subset every N optimizer steps.")
    p.add_argument("--dev_subset", type=int, default=2000,
                   help="Number of dev examples used for checkpoint selection (-1 = all).")
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=40,
                   help="Generation length for dev checks (use ~100 for the verification "
                        "task, whose corrections are full world states).")
    p.add_argument("--patience", type=int, default=0,
                   help="Early stopping: stop after this many dev checks without improvement "
                        "(0 = off).")
    p.add_argument("--resume", action="store_true",
                   help="Save resumable state at every dev check and continue from "
                        "<output_dir>/resume if it exists (for long runs on Colab).")
    p.add_argument("--train_limit", type=int, default=None,
                   help="Use only the first N training examples (for debugging).")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true", help="bf16 autocast (CUDA only).")
    return p.parse_args()


def target_only_loss(model, batch):
    """Next-token cross-entropy over target positions only.

    Same value as model(**batch).loss, but the output projection (hidden -> 50k-word
    vocabulary) runs only on the ~10-15 target positions instead of all ~150-300
    positions. For small models that projection dominates the cost, so this makes
    from-scratch training of the tiny model several times cheaper.
    """
    hidden = model.base_model(input_ids=batch["input_ids"],
                              attention_mask=batch["attention_mask"]).last_hidden_state
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    logits = model.get_output_embeddings()(hidden[:, :-1][mask])
    return torch.nn.functional.cross_entropy(logits.float(), labels[mask])


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    emb = model.get_input_embeddings().weight.numel()
    return total, total - emb


def main():
    args = parse_args()
    if args.arch and not args.random_init:
        sys.exit("--arch only applies with --random_init")
    set_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    if args.random_init:
        config = AutoConfig.from_pretrained(args.model_name)
        if args.arch:
            for k, v in ARCH_PRESETS[args.arch].items():
                setattr(config, k, v)
        model = AutoModelForCausalLM.from_config(config)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    total, non_emb = count_params(model)
    print(f"model: {'random init' if args.random_init else 'pretrained ' + args.model_name}"
          f"{' (' + args.arch + ')' if args.arch else ''}; "
          f"{model.config.n_layer} layers, hidden {model.config.n_embd}, {model.config.n_head} heads; "
          f"{non_emb / 1e6:.1f}M params excluding token embeddings ({total / 1e6:.1f}M total)")

    train_examples = load_examples(args.train_file, limit=args.train_limit)
    dev_examples = load_examples(args.dev_file)
    if args.dev_subset > 0 and args.dev_subset < len(dev_examples):
        rng = random.Random(args.seed)
        dev_examples = rng.sample(dev_examples, args.dev_subset)
    print(f"train: {len(train_examples)}  dev (selection): {len(dev_examples)}")

    train_ds = BoxesLMDataset(train_examples, tokenizer, args.max_length)
    print(f"max train sequence length: {max(len(x[0]) for x in train_ds.items)} tokens")
    collate = make_collate(tokenizer.pad_token_id)
    batches_per_epoch = math.ceil(len(train_ds) / args.batch_size)

    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.num_epochs)
    print(f"{steps_per_epoch} optimizer steps per epoch "
          f"(effective batch {args.batch_size * args.grad_accum}); {total_steps} steps in total")
    no_decay = ["bias", "ln_", "layernorm", "LayerNorm"]
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(args.warmup_ratio * total_steps), total_steps)
    use_bf16 = args.bf16 and device.type == "cuda"
    if args.bf16 and device.type != "cuda":
        print("NOTE: --bf16 only applies on CUDA; training in fp32.")
    if use_bf16:
        gpu = torch.cuda.get_device_name()
        if torch.cuda.get_device_capability()[0] < 8:
            print(f"WARNING: {gpu} has no native bf16 support (needs Ampere or newer, e.g. L4/A100); "
                  "bf16 will be slow here. Re-run without --bf16 (BF16= in the wrapper scripts).")
        print(f"bf16 autocast: on ({gpu})")
    else:
        print("bf16 autocast: off (fp32)")

    def run_dev(step):
        preds = generate_predictions(model, tokenizer, dev_examples, device,
                                     batch_size=args.eval_batch_size,
                                     max_new_tokens=args.max_new_tokens, show_progress=False)
        tokenizer.padding_side = "right"
        model.train()
        em = exact_match(preds, dev_examples)
        print(f"[step {step}] dev exact match = {em:.4f}")
        return em

    best_em, step, history, bad_evals, epoch, skip_batches = -1.0, 0, [], 0, 0, 0
    resume_dir = os.path.join(args.output_dir, "resume")
    resume_file = os.path.join(resume_dir, "state.pt")
    if args.resume and os.path.exists(resume_file):
        state = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, epoch, best_em = state["step"], state["epoch"], state["best_em"]
        history, bad_evals = state["history"], state["bad_evals"]
        skip_batches = state["batch_in_epoch"]
        print(f"RESUMED from step {step} (epoch {epoch}, best dev EM {best_em:.4f})")

    def save_resume(next_epoch, next_batch):
        """Save everything needed to continue at batch `next_batch` of epoch `next_epoch`."""
        os.makedirs(resume_dir, exist_ok=True)
        tmp = resume_file + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "step": step, "epoch": next_epoch,
                    "batch_in_epoch": next_batch, "best_em": best_em,
                    "history": history, "bad_evals": bad_evals}, tmp)
        os.replace(tmp, resume_file)  # never leave a half-written state file

    model.train()
    t0 = time.time()
    running, done, stop_reason = 0.0, step >= total_steps, ""
    while not done:
        # deterministic per-epoch shuffle, so a resumed run sees the same batch order
        order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(args.seed + epoch))
        for b in range(skip_batches, batches_per_epoch):
            idx = order[b * args.batch_size:(b + 1) * args.batch_size].tolist()
            batch = {k: v.to(device) for k, v in collate([train_ds[i] for i in idx]).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = target_only_loss(model, batch) / args.grad_accum
            loss.backward()
            running += loss.item()
            if (b + 1) % args.grad_accum != 0 and b + 1 != batches_per_epoch:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0:
                print(f"[step {step}/{total_steps}] epoch={epoch + (b + 1) / batches_per_epoch:.2f} "
                      f"loss={running / args.log_every:.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time() - t0:.0f}s")
                running = 0.0

            if step % args.eval_every == 0 or step == total_steps:
                em = run_dev(step)
                history.append({"step": step, "epoch": round(epoch + (b + 1) / batches_per_epoch, 3),
                                "dev_exact_match": em})
                if em > best_em:
                    best_em, bad_evals = em, 0
                    model.save_pretrained(os.path.join(args.output_dir, "best"))
                    tokenizer.save_pretrained(os.path.join(args.output_dir, "best"))
                    print(f"  saved new best checkpoint (dev EM {em:.4f})")
                else:
                    bad_evals += 1
                if args.patience and bad_evals >= args.patience:
                    stop_reason = f"early stop: no dev improvement in {bad_evals} checks"
                if args.resume:
                    if b + 1 == batches_per_epoch:
                        save_resume(epoch + 1, 0)
                    else:
                        save_resume(epoch, b + 1)

            if step >= total_steps or stop_reason:
                done = True
                break
        skip_batches = 0
        epoch += 1

    print(stop_reason or f"reached {total_steps} steps")
    model.save_pretrained(os.path.join(args.output_dir, "last"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "last"))
    with open(os.path.join(args.output_dir, "dev_history.json"), "w") as f:
        json.dump({"best_dev_exact_match": best_em, "steps_trained": step,
                   "stopped_early": bool(stop_reason), "history": history}, f, indent=2)
    print(f"done. best dev EM = {best_em:.4f}; checkpoints in {args.output_dir}/{{best,last}}")


if __name__ == "__main__":
    main()
