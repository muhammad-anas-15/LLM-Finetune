# LLM Fine-Tuning with QLoRA

Fine-tune a small instruction model on [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
with QLoRA on a free Google Colab T4, then compare the base and fine-tuned
models on the same held-out test set.

The project uses a config switch for quantization, so the same pipeline runs as
QLoRA (4-bit base, LoRA adapters), LoRA on a full-precision base, or full
fine-tuning. All documents are plain instructions and responses; an optional
context is placed in the user turn under a `Context:` label.

Results are saved as files. The notebook ships without stored outputs, so every
number you see is produced by your own run.

## What the pipeline does

1. Load Dolly 15k (or a local instruction JSONL), print its shape and samples.
2. Explore categories, empty fields, duplicates and token lengths.
3. Drop empty instructions/responses and exact duplicates.
4. Format rows into the model's chat template.
5. Drop examples over `data.max_length` tokens instead of truncating answers.
6. Shuffle with a fixed seed, take `data.num_samples` (1000) and split
   800 train / 100 validation / 100 test.
7. Evaluate the base model on test (loss, perplexity, ROUGE-L, answers).
8. Attach LoRA, print trainable vs total parameters, train.
9. Evaluate the fine-tuned model on the same test rows with the same prompts,
   quantization and greedy decoding.
10. Save metrics, a prompt-by-prompt comparison, the loss curve, and the adapter.

The test split is never used for training or tuning.

## Project layout

```
llm-finetune/
├── AGENTS.md
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/config.yaml
├── src/finetune/
│   ├── __init__.py
│   ├── config.py      # load and validate YAML into dataclasses
│   ├── data.py        # load, explore, clean, format, split
│   ├── model.py       # tokenizer, 4-bit/normal load, LoRA, generate, reload
│   ├── train.py       # SFTTrainer setup, train, save adapter and logs
│   └── evaluate.py    # metrics and before/after comparison
├── notebooks/finetune_colab.ipynb
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_data.py
    ├── test_model.py
    ├── test_train.py
    └── test_evaluate.py
```

## Setup

CPU tests work locally; 4-bit training needs a CUDA GPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run the CPU suite:

```bash
python -m pytest -q
```

The GPU-marked test is skipped when no CUDA device is present. In Colab:

```bash
python -m pytest -q -m gpu
```

Local CPU run used for this build (Python 3.12.6, torch 2.15.0+cpu,
transformers 5.25.1, trl 1.19.0): `93 passed, 1 skipped`. The skip is the GPU
test.

## Model access

The default model is `meta-llama/Llama-3.2-1B-Instruct`, which is gated:

1. Open the model page on Hugging Face and accept the license.
2. Create a read token at https://huggingface.co/settings/tokens.
3. In Colab, open Secrets (key icon), add `HF_TOKEN`, and enable it for the
   notebook. The login cell also reads `HF_TOKEN` from the environment.

Fallback: `Qwen/Qwen2.5-1.5B-Instruct` is not gated. To switch, edit
`model.name` (and `model.fallback_name`) in `configs/config.yaml`. The fallback
name is informational only; there is no automatic switch. `attach_lora` checks
that every `lora.target_modules` entry exists in the chosen model and raises a
clear `ValueError` otherwise.

## Dataset facts

- `databricks/databricks-dolly-15k`, downloaded from the Hugging Face Hub.
- 15,011 rows and four string columns: `instruction`, `context`, `response`,
  `category`.
- Written by Databricks employees, English instruction-following text, stored as
  JSON Lines. License: CC BY-SA 3.0. The dataset is not gated.

To use custom data, set `data.local_jsonl` to a local JSONL path and set
`data.dataset_name: null` (validation requires exactly one data source). Each
row needs `instruction`, `context` (may be empty) and `response`; `category` is
optional.

## Configuration

Everything lives in `configs/config.yaml`; the code validates keys, types and
ranges and reports all problems at once.

| Section | Notable settings |
|---|---|
| `run` | `name`, `results_dir` |
| `model` | `name`, `fallback_name`, `dtype`, `trust_remote_code` |
| `data` | dataset path, `num_samples`, split sizes, `max_length`, `seed` |
| `quantization` | `enabled`, `load_in_4bit`, `quant_type: nf4`, `double_quant`, `compute_dtype` |
| `lora` | `enabled`, `r`, `alpha`, `dropout`, `target_modules`, `bias` |
| `train` | `epochs`, `batch_size`, `grad_accum`, `lr`, `gradient_checkpointing`, `fp16`, `bf16`, `seed`, logging/save steps, `output_dir` |
| `eval` | `max_new_tokens`, `batch_size` |

- QLoRA is the default (quantization on, LoRA on).
- LoRA on a full-precision base: set `quantization.enabled: false` and
  `quantization.load_in_4bit: false`.
- Full fine-tuning: also set `lora.enabled: false`. Step 15 of the notebook
  saves a LoRA adapter and will fail in this mode because there is no adapter;
  skip that step.
- The validation error `quantization.load_in_4bit must be true when
  quantization.enabled is true` means the two switches disagree.

## Colab walkthrough

Open `notebooks/finetune_colab.ipynb` in Colab, choose a T4 runtime, and run the
cells in order. Each section has a markdown explanation:

1. Check the GPU (`nvidia-smi`, CUDA availability).
2. Clone the repo and install `requirements.txt` plus the editable package.
3. Log in to Hugging Face with the `HF_TOKEN` secret.
4. Mount Drive and point checkpoints/results at Drive.
5. Run the GPU tests.
6. Load and explore Dolly 15k.
7. Clean, format and split the data.
8. Load the tokenizer and base model.
9. Evaluate and save the baseline.
10. Attach LoRA and print parameter counts.
11. Train and show train/validation loss.
12. Save run artifacts and display the loss curve.
13. Evaluate the fine-tuned model.
14. Save `metrics.json` and `comparison.csv` and show the comparison.
15. Save the adapter to Drive.
16. Restart, reload the adapter from Drive and generate one answer.

Training resumes from the latest checkpoint in
`<results>/checkpoints` when one exists. `train.save_steps` controls how often
checkpoints are written; keep them on Drive to survive a runtime reset.

## Results

Files in `results/<run_name>/` (on Drive in Colab):

| File | Contents |
|---|---|
| `config_used.yaml` | exact config of the run |
| `versions.txt` | Python and package versions |
| `data_report.json` | raw counts, exploration, cleaning, filtering, split sizes |
| `train_log.csv` | trainer log history (loss, eval loss, learning rate, steps) |
| `loss_curve.png` | training and validation loss by step |
| `run_summary.json` | training time, peak GPU memory, trainable/total parameters |
| `metrics.json` | test loss, perplexity, ROUGE-L, token and example counts for base and fine-tuned |
| `comparison.csv` | `prompt`, `reference`, `base answer`, `fine-tuned answer` |
| `adapter/` | saved LoRA adapter (notebook step 15) |

How to read the numbers:

- **Test loss** is mean token cross-entropy over each full formatted sequence
  (prompt and answer), so it measures next-token fit, not answer quality alone.
  Lower is better.
- **Perplexity** is `exp(test loss)`. Lower is better.
- **ROUGE-L** is the mean LCS-based F-measure with no stemming, between the
  generated answer and the reference. It rewards word overlap and is a weak
  judge of open-ended answers; do not read it as an overall quality score.
- **Base vs fine-tuned** uses the same 100 test rows, the same formatted prompts,
  the same quantization and greedy decoding. `comparison.csv` shows the actual
  answers.

Report the measured numbers as they are, including when the fine-tuned model is
worse. A 1000-row subset trained for one epoch is a small experiment; differences
can be noisy.

## Tests

- Unit: config validation, cleaning/formatting, split sizes, metric maths.
- Negative: missing columns, empty data, bad config values, missing files.
- Data quality: no empty responses, no overlap between train/val/test.
- Model: only LoRA weights are trainable; frozen weights do not change.
- Save/reload: a reloaded adapter reproduces the same generation.
- Reproducibility: the same seed gives the same split.
- Integration: data -> model -> short train -> evaluate on tiny synthetic data.
- GPU smoke (`-m gpu`): 4-bit load, LoRA attach and a forward/backward pass.

CPU tests use the tiny model `hf-internal-testing/tiny-random-LlamaForCausalLM`
and made-up rows, so no dataset download or GPU is needed.

## Troubleshooting

- **CUDA not available**: Runtime > Change runtime type > T4 GPU, then rerun from
  cell 1. 4-bit QLoRA cannot train on CPU.
- **bitsandbytes error on CPU**: expected. CPU tests disable 4-bit; train only on
  a GPU runtime.
- **401/403 for the model**: accept the license on the model page, check that the
  token is a read token, and rerun the login cell. Or switch to the Qwen model.
- **CUDA out of memory**: lower `train.batch_size` or `data.max_length`, restart
  the runtime, and close other notebooks. Baseline and fine-tuned evaluation must
  keep identical settings; re-run the baseline after changing eval settings.
- **LoRA target modules not found**: the chosen model uses different projection
  names. Inspect `model.named_modules()` and update `lora.target_modules`.
- **Adapter save fails after full fine-tuning**: expected, there is no adapter.
  Save the full model instead or keep `lora.enabled: true`.
- **Want a fresh run**: delete `results/<run_name>` and
  `results/checkpoints` on Drive. Otherwise the notebook resumes from the latest
  checkpoint.
- **Evaluation is slow**: 100 test prompts generate up to `eval.max_new_tokens`
  (256) tokens each, greedily, twice (base and fine-tuned). This is expected on a
  T4. Do not change `max_new_tokens` for only one side of the comparison.
