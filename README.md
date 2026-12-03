# LLM Fine-Tuning with QLoRA

This repository fine-tunes a small instruction-following language model with
QLoRA and compares its answers before and after fine-tuning.

## What we are doing

- Base model: `meta-llama/Llama-3.2-1B-Instruct`
  (fallback: `Qwen/Qwen2.5-1.5B-Instruct`)
- Dataset: [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
  a public set of 15,011 English instruction/response examples (CC BY-SA 3.0)
- Goal: measure whether fine-tuning improves answer quality on the same
  held-out test examples.

## Technique

- **QLoRA**: a 4-bit nf4 quantized base model with LoRA adapters
  (r=16, alpha=32, dropout=0.05, applied to the attention projections).
- Built with Hugging Face `transformers`, `peft`, `trl` and `bitsandbytes`.
- Before and after are compared with identical test rows, prompts,
  quantization and greedy decoding.

## How to use

1. Clone the repository:

   ```bash
   git clone https://github.com/muhammad-anas-15/LLM-Finetune.git
   cd LLM-Finetune
   ```

2. Install the requirements:

   ```bash
   pip install -r requirements.txt
   ```

3. Open `notebooks/finetune_colab.ipynb` in Google Colab with a free T4 GPU and
   run the cells in order.

4. The default model is gated. Accept its license on the model page and add a
   Hugging Face read token as `HF_TOKEN` in Colab Secrets before running.
   The Qwen fallback is not gated.

## Measured Results (Colab T4 Run)

One run of `notebooks/finetune_colab.ipynb` on a free Google Colab T4, using
`meta-llama/Llama-3.2-1B-Instruct` with QLoRA for 1 epoch. Both models were
evaluated on the same 100 test rows with the same prompts, quantization and
greedy decoding.

### Test metrics (`metrics.json`)

| Metric | Base model | Fine-tuned model |
|---|---|---|
| Test loss | 3.5465648400235072 | 1.966742565199344 |
| Perplexity | 34.6939333419368 | 7.1473564795338405 |
| ROUGE-L | 0.20471022910090053 | 0.3107958847608018 |
| Test examples | 100 | 100 |
| Test tokens | 15258 | 15258 |

### Run summary (`run_summary.json`)

| Field | Value |
|---|---|
| Training time (seconds) | 134.6 |
| Peak GPU memory (GB) | 1.538 |
| Global steps | 50 |
| Training loss | 2.0791844940185547 |
| Epochs | 1.0 |
| Total parameters | 752683008 |
| Trainable parameters | 3407872 |
| Trainable share (%) | 0.4528 |

### Data (`data_report.json`)

| Field | Value |
|---|---|
| Raw rows | 15011 |
| Columns | `instruction`, `context`, `response`, `category` |
| Exact duplicates dropped | 8 |
| Empty rows dropped | 0 |
| Rows after cleaning | 15003 |
| Examples over `max_length` 512 dropped | 962 |
| Rows after formatting | 14041 |
| Train / validation / test rows | 800 / 100 / 100 |

Category counts: `open_qa` 3742, `general_qa` 2191, `classification` 2136,
`closed_qa` 1773, `brainstorming` 1766, `information_extraction` 1506,
`summarization` 1188, `creative_writing` 709. Empty context rows: 10544.

### Artifacts

Full artifacts live in `results/llama32-1b-qlora-dolly1k/`:
`metrics.json`, `run_summary.json`, `data_report.json`, `train_log.csv`,
`loss_curve.png`, `comparison.csv`, `config_used.yaml`, `versions.txt` and
`colab_freeze.txt`. Exact per-prompt answers are in
[`comparison.csv`](results/llama32-1b-qlora-dolly1k/comparison.csv).

![Training and validation loss](results/llama32-1b-qlora-dolly1k/loss_curve.png)
