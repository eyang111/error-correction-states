import os
import random
import sys
from typing import List

import numpy as np
import torch

from boxes_data import BoxesExample, clean_prediction


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def generate_predictions(model, tokenizer, examples: List[BoxesExample], device,
                         batch_size: int = 32, max_new_tokens: int = 40,
                         show_progress: bool = True) -> List[str]:
    """Greedy decoding from each prompt; returns cleaned predictions."""
    model.eval()
    tokenizer.padding_side = "left"
    preds = []
    rng = range(0, len(examples), batch_size)
    if show_progress:
        from tqdm import tqdm
        rng = tqdm(rng, desc="generate", file=sys.stdout)
    for start in rng:
        batch = examples[start:start + batch_size]
        enc = tokenizer([ex.prompt for ex in batch], return_tensors="pt",
                        padding=True).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        for seq in tokenizer.batch_decode(gen, skip_special_tokens=True):
            preds.append(clean_prediction(seq))
    return preds


def exact_match(preds: List[str], examples: List[BoxesExample]) -> float:
    """Quick string exact match (used for checkpoint selection during training).

    The official metric (order-insensitive item sets etc.) is computed by
    src/evaluation/compute_metrics.py in evaluate_gpt2.py.
    """
    return float(np.mean([p == ex.eval_target for p, ex in zip(preds, examples)]))


def evaluation_module():
    """Import src/evaluation/compute_metrics.py without packaging the repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "evaluation"))
    import compute_metrics  # noqa: E402
    return compute_metrics
