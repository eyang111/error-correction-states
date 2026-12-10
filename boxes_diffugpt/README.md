# DiffuGPT-m on Boxes: fine-tuning baseline

Fine-tunes the released DiffuGPT-medium ([diffusionfamily/diffugpt-m](https://huggingface.co/diffusionfamily/diffugpt-m)) on the Boxes entity-tracking data ([Kim & Schuster, ACL 2023](https://github.com/sebschu/entity-tracking-lms), Base split) with DiffuLLaMA's own `ddm-sft` code. It then picks a checkpoint by dev accuracy and reports queried-box accuracy on the held-out test split.

## Run

Use a fresh Python 3.11 environment (the DiffuLLaMA authors used 3.11 with transformers 4.44.2):

```bash
conda create -n diffugpt python=3.11 -y && conda activate diffugpt
```

Then run these in order from this folder:

```bash
bash 0_setup.sh
```

```bash
bash 1_convert.sh
```

```bash
bash 2_preflight.sh
```

```bash
bash 3_train.sh
```

```bash
bash 4_select_and_test.sh
```

Everything (clones, data, weights, checkpoints, results) goes in `work/` next to these scripts. To use another disk, prefix each command with `WORK=/path/with/space`. Training and decoding use every GPU torch can see; limit them with `CUDA_VISIBLE_DEVICES`.

| Script | What it does |
|---|---|
| `0_setup.sh` | Clones [HKUNLP/DiffuLLaMA](https://github.com/HKUNLP/DiffuLLaMA) and entity-tracking-lms, installs the authors' pinned packages, downloads DiffuGPT-m to `work/models/diffugpt-m`, and unzips the Base split (`t5_boxes_nso_exp2_max3`) |
| `1_convert.sh` | Step 2 of the plan: converts rows to `instruction`/`output` and registers them in `DiffuLLaMA/LLaMA-Factory/data/dataset_info.json` |
| `2_preflight.sh` | Decodes one of the longest examples and checks that the initial boxes, the final query and the answer all fit. Also checks the DiffuGPT-m weights really load |
| `3_train.sh` | Step 3: `ddm-sft` fine-tuning with the authors' recipe |
| `4_select_and_test.sh` | Dev accuracy for every checkpoint, picks the best, then reports test accuracy for that one |

## Conversion (`convert_boxes.py`)

| DiffuGPT field | From a Boxes row | Example |
|---|---|---|
| `instruction` | `sentence_masked` up to `<extra_id_0>`, trimmed | `Box 0 contains the coffee and the egg, ... Remove the egg from Box 0. Box 0` |
| `output` | `masked_content` without the leading `<extra_id_0>`, trimmed | `contains the coffee` / `is empty` |

`sentence` contains the answer, so it is never model input. Every row is checked to satisfy `f"{instruction} {output}." == sentence`, and the script also checks that no dev or test prompt appears in train. `numops` and `sample_id` are kept for evaluation. Registered datasets:

| Name | Rows | Used for |
|---|---|---|
| `boxes_train` | 90,090 | training |
| `boxes_dev_loss` | 1,024 random dev rows | diffusion loss logged during training |
| `boxes_dev_select` | 2,730 (every row of 30 dev samples) | checkpoint selection by accuracy |
| `boxes_dev` | 20,020 | optional: `DEV_SET=boxes_dev` |
| `boxes_test` | 90,090 | final number, decoded once |

## Training config vs the authors' `gpt2_full_ddm-sft.yaml`

`configs/boxes_ddm_sft.yaml` is their file with the changed lines marked. Unchanged: `ddm-sft`, full fine-tuning, lr 3e-4, cosine schedule, 2,000 warmup steps, bf16, `anneal_steps: 1`, `shift: true`, `template: empty` and `cutoff_len: 256`. The longest Boxes example is 239 tokens with DiffuLLaMA's tokenizer, which splits digits, so 256 fits everything.

| Setting | Authors (GSM8K) | Here | Why |
|---|---|---|---|
| `checkpoint_dir` | their own pretraining output | released DiffuGPT-m | the plan |
| batch | 128 per GPU | 128 total, split as per-GPU batch × accumulation × GPUs | same schedule on any machine; per-GPU size chosen from GPU memory |
| epochs | 200 | 20 (≈704 steps/epoch, ≈14k steps) | Boxes is a narrow task; the dev selection picks the step |
| eval during training | `val_size: 64` carved out of train | diffusion loss on `boxes_dev_loss` | keeps train intact |
| checkpoints | last 2 | all, model weights only (~1.4 GB each, every 1,000 steps) | needed for dev selection |
| DeepSpeed | ZeRO-2 | off (plain DDP via torchrun) | not needed for 355M parameters |

Knobs (environment variables for `3_train.sh`): `EPOCHS`, `GLOBAL_BATCH`, `PER_DEVICE_BATCH` (set this if you hit out-of-memory), `EXTRA_ARGS="learning_rate=1e-4 save_steps=500"`, `RUN_NAME` (gives each run its own output folder), and `WANDB_MODE=online` (the default is offline; DiffuLLaMA's trainer always calls wandb).

## Two problems in DiffuLLaMA's training path (fixed in `train_launcher.py`)

Both reproduce with the pinned packages, and either one stops training:

1. **Multi-GPU crash.** `llamafactory-cli train` applies the authors' GPT-2 4D attention-mask patch only in its own process. With more than one GPU it relaunches `launcher.py` under torchrun, and those workers never apply the patch. Both ranks then die on the first step with `The size of tensor a (65536) must match the size of tensor b (256)`. The launcher here applies the patch in every process.
2. **Crash at the first checkpoint.** Without DeepSpeed, transformers 4.44 refuses to save the model as safetensors because `lm_head` shares its weight with `embed_tokens` and the class doesn't declare the tie. The launcher declares the tie. Checkpoints then have the same 292-tensor layout as the released DiffuGPT-m.

`0_setup.sh` also pins three packages so that today's pip can install the authors' requirements: `pyarrow<18` (newer versions need numpy 2, and DiffuLLaMA pins numpy<2), `pandas<3` (pandas 3 breaks the Boxes authors' metrics script) and `rich`.

## Evaluation (`eval_boxes.py`)

- **Inputs** use the training layout, `[bos] prompt [sep] … [pad]` padded to 256, built with DiffuLLaMA's own preprocessing function. Answer positions are blanked, so gold tokens never reach the model.
- **Decoding** uses the authors' sampler (`llamafactory.train.ddm.trainer.generate_samples`) in the argmax mode they use for GSM8K: 64 diffusion steps, `logits_temp` 0.98, most-confident positions unmasked first. Change it with `--diffusion_steps`, passed through `4_select_and_test.sh`. Use the same setting for dev and test, and a separate `EVAL_DIR` for each setting.
- **Answer** is the text after `[sep]` up to the first `[eos]` or `[pad]`.
- **Scoring** follows Kim & Schuster's `compute_metrics.py`: a prediction is correct if it equals the gold answer or lists exactly the same objects.
- **Outputs**, in `work/eval/<run>/{dev,test}/<checkpoint>/`:
  - `metrics.json`: accuracy, exact match, all-7-boxes state accuracy, accuracy by `numops` and by empty/non-empty gold
  - `predictions.jsonl`
  - `compute_metrics/`, so you can cross-check with the authors' script:

```bash
python work/entity-tracking-lms/src/evaluation/compute_metrics.py --model_output work/eval/diffugpt-m-boxes/test/<checkpoint>/compute_metrics/preds.tsv --gold_data work/eval/diffugpt-m-boxes/test/<checkpoint>/compute_metrics/gold.jsonl
```

- **Throughput**: decoding runs one process per GPU and resumes if interrupted. The progress lines show rows/s and an ETA. Each row costs 64 forward passes over 256 positions. Dev selection decodes 2,730 rows per checkpoint; test decodes 90,090 rows once.

## What has been tested

These were run on CPU, without a GPU, using the real Boxes data and the real DiffuGPT-m weights unless stated otherwise:

- `0_setup.sh`, `1_convert.sh` and `2_preflight.sh` ran in a fresh Python 3.11 venv with real pip, starting with only torch installed.
- Conversion of all 200,200 rows passed its consistency checks.
- `2_preflight.sh` passed every check. That includes all 292 checkpoint tensors loaded bit-identically, a tied `lm_head`, bidirectional attention, and the longest example surviving intact.
- Two real training steps ran through the launcher: dev loss logged, checkpoint saved and reloaded.
- A 2-process torchrun/DDP run used a tiny stand-in model. Under the same conditions, the authors' launcher crashes as described above.
- Answer extraction recovered 300/300 gold answers from a perfect sampler output. Sharded and single-process decoding gave identical predictions. The output files pass `compute_metrics.py` (2730/2730 for oracle predictions).

Not tested: a GPU run. There are no accuracy, speed or memory numbers yet. The per-GPU batch sizes chosen from GPU memory are estimates.

## Error-correction experiment

Each example gives the model the **true** previous state, an action and a candidate next state. The model answers `Yes` (the candidate is correct) or `No`, followed in both cases by the true next state. Prompts are always built from the true previous state, so the model's own predictions are never fed forward (teacher forcing). Every step can therefore be scored on its own.

```
instruction: <true previous state> <action> Proposed state: <candidate>
output:      Yes. <true next state>     (candidate = true next state)
             No. <true next state>      (candidate = erroneous state)
```

Why this format: the first experiment used `CORRECT` versus `INCORRECT. <true next state>`. During masked-diffusion training the rest of the answer gave the verdict away: padding right after the verdict meant CORRECT, state text meant INCORRECT. `CORRECT` and `INCORRECT` are also 2 and 3 GPT-2 tokens, which shifts every later token. So the model rarely had to decide from the prompt, and at test time it flagged only ~10% of errors, even on its own training examples. In this format the two answers for a step differ in exactly one token, the verdict. `bash 5_make_correction_data.sh --answer_format short` regenerates the first experiment's data exactly; the prompts are identical in both formats.

| Step | Command |
|---|---|
| 1. Build the data | `bash 5_make_correction_data.sh` |
| 2. Clean checkpoint, before fine-tuning | `bash 6_eval_correction.sh $CLEAN_CKPT tracker` |
| Model-free floor (no GPU) | `bash 6_eval_correction.sh rule` |
| 3. Fine-tune on the correction train split | `bash 7_train_correction.sh` |
| 4. Fine-tuned model on the same dev examples | `bash 6_eval_correction.sh work/outputs/diffugpt-m-correction-full direct` |

`CLEAN_CKPT` defaults to `work/baselines/diffugpt-m-clean-epoch1`; to point at another clean checkpoint, prefix the commands with `CLEAN_CKPT=/path/to/it`. `SPLIT=boxes_corr_test` scores the test split, once, at the end.

- **Data** (`make_correction_data.py`): trajectories come from Kim & Schuster's generator with the Base-split settings (7 boxes, 2 objects per box on average, at most 3, 12 operations). At every step, the true next state gets one error: an object added, removed, or moved to another box, chosen uniformly. The teammate's `generate_erroneous_states.py` is included unmodified. Its helpers keep the states valid, and its other error types are available through `--errors`. Splits are by whole trajectory: 4,000 / 200 / 500 trajectories give 96,000 / 4,800 / 12,000 examples, half with a true candidate and half with a corrupted one. Generation is deterministic.
- **Tracker mode** (step 2): the clean checkpoint has never seen the CORRECT/INCORRECT format, so in direct mode it scores about 0 for that reason alone. Tracker mode asks it, in its own format, for the contents of each box after the action. The candidate is judged CORRECT if it matches that predicted state, and the predicted state serves as the repair.
- **More errors where the action happened** (`--train_action_box_share 0.5`): by default only 26% of errors involve a box the action changed, so copying the proposed state for those boxes is right 87% of the time in training. With 0.5, half of the training steps get an error that must involve one of those boxes (63% of errors overall), and copying them is right only ~69% of the time. Dev and test stay byte-identical.
- **Untouched-box rule** (`rule`, no model): flags a candidate if any box the action doesn't name differs from the previous state, and repairs by copying those boxes back. On dev: 92.8% detection accuracy (flags 85.7% of corrupted candidates, never flags a true one), 74.0% exact repair. A model has to beat this to show it does more than copy.
- **Where the errors are** (dev, 2,400 corrupted candidates): 1,777 only in boxes the action left untouched, 344 only in boxes it changed, 279 in both (a move can hit one of each). The rule scores 0 on the 344 action-only errors by construction, so that row is the test of whether a model notices an action executed wrongly.
- **Metrics** (`eval_correction.py`):
  - detection: accuracy, the share of corrupted candidates flagged, the share of true candidates accepted, precision and F1
  - repair: exact match with the true next state, and the share of boxes right
  - adopted-state accuracy: whether the state you would keep (the candidate if CORRECT, otherwise the repair) is the true next state
  - verdict read off the written state (direct mode, new format): detection if the verdict is taken to be `Yes` exactly when the written state equals the candidate
  - per error kind and location (new format and tracker mode): how often the written state is right, and how often it just repeats the candidate
  - written state (new format and tracker mode): whether the state the model writes is the true next state, and whether its verdict agrees with that state. Copying the candidate shows up as a low written-state score with high agreement; a model that knows the state but gives bad verdicts shows the reverse
  - breakdowns by error kind, by action type, and by error location (action boxes only / untouched boxes only / both), with counts

## Data note

The Boxes authors ship the data password-protected and ask that the unzipped files never be committed to a repository. `work/` is git-ignored here, and the converted files inside the DiffuLLaMA clone are added to that clone's `.git/info/exclude`.
