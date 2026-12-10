"""
Shared data handling for decoder-only (autoregressive) models on the boxes data.

The released T5 files store each example as a masked sentence:

    sentence_masked: "... Box 6 is empty. <ops>. Box 0 <extra_id_0> ."
    masked_content:  "<extra_id_0> contains the machine and the paper"

For a left-to-right model we turn this into a prefix/continuation pair:

    prompt: "... Box 6 is empty. <ops>. Box 0"
    target: " contains the machine and the paper."

The model is trained to generate `target` given `prompt` (loss only on target).
The same (prompt, target) pairs can be reused by other models (e.g. a diffusion
LM) so that every model sees identical inputs.

`to_eval_fields` produces the (target, input) strings in exactly the format of
the released T5 predictions so `src/evaluation/compute_metrics.py` can be used
unchanged.
"""

import json
from dataclasses import dataclass
from typing import List, Optional

MASK = "<extra_id_0>"


@dataclass
class BoxesExample:
    prompt: str          # "... Box 0"
    target: str          # " contains the machine and the paper."
    eval_target: str     # "contains the machine and the paper"   (TSV `target`)
    eval_input: str      # "... Box 0 ."                          (TSV `input`)
    numops: int
    sample_id: int


def parse_example(d: dict) -> BoxesExample:
    masked = d["sentence_masked"]
    assert masked.endswith(f" {MASK} ."), masked[-40:]
    prompt = masked[: -len(f" {MASK} .")]
    content = d["masked_content"].replace(f"{MASK} ", "", 1).strip()
    ex = BoxesExample(
        prompt=prompt,
        target=" " + content + ".",
        eval_target=content,
        eval_input=prompt + " .",
        numops=d["numops"],
        sample_id=d["sample_id"],
    )
    # sanity check: prompt + target reconstructs the full sentence
    assert ex.prompt + ex.target == d["sentence"], (ex.prompt + ex.target, d["sentence"])
    return ex


def load_examples(path: str, limit: Optional[int] = None) -> List[BoxesExample]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            examples.append(parse_example(json.loads(line)))
    return examples


def clean_prediction(generated: str) -> str:
    """Turn raw generated text into the TSV `prediction` field.

    Keeps everything up to the first period (the end of the queried
    statement) and strips whitespace, mirroring the T5 prediction format.
    """
    text = generated.split(".")[0]
    return " ".join(text.split())
