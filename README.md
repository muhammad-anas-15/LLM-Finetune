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

## Results

The fine-tuning results and before/after comparison will be shared in this
README once the Colab run is complete.
