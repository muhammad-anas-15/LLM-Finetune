# Project: LLM Fine-Tuning with LoRA / QLoRA
 
You are a senior ML engineer. Plan first, then build in small verified steps.
 
## 1. Goal
Fine-tune a small instruction model with QLoRA (LoRA as a config switch) on a
free Google Colab T4, then show a measured before/after comparison.
 
## 2. Hard rules (no hallucinations)
- Never invent an API, parameter, version, metric, output or dataset fact.
- Before using a library call, check the installed package or its official docs.
- If you cannot verify something, say "NOT VERIFIED" and ask.
- Never claim code or tests ran unless you ran them. Show the command and output.
- Never write fake results into the README or notebook. Leave outputs empty.
- No secrets in code. Read HF_TOKEN from Colab Secrets or an environment variable.
- Create only the files listed in section 5. Ask before adding any other.
 
## 3. Tools and their use
| Tool | Use |
|---|---|
| Python 3 | Language |
| PyTorch | Training backend |
| transformers | Model, tokenizer, generation |
| datasets | Download, split, map data |
| peft | LoRA adapters |
| bitsandbytes | 4-bit loading (GPU only) |
| trl | SFTTrainer, SFTConfig |
| accelerate | Device placement |
| evaluate, rouge_score | ROUGE-L |
| pandas, matplotlib | Tables and loss curve |
| PyYAML | Config file |
| pytest | Tests |
| git | Version control, cloning into Colab |
 
After the first successful Colab install, pin the exact working versions in
requirements.txt. Do not guess version numbers.
 
## 4. Model and data
- Default model: meta-llama/Llama-3.2-1B-Instruct (gated, needs approval).
- Fallback: Qwen/Qwen2.5-1.5B-Instruct. Changing model means editing config only.
  Check that LoRA target_modules exist in the chosen model.
- Dataset: databricks/databricks-dolly-15k from the Hugging Face Hub.
  - Source: written by Databricks employees. License: CC BY-SA 3.0.
  - Type: English instruction-following text, JSON Lines.
  - Expected: 15,011 rows, 4 string columns:
    instruction, context, response, category.
  - Verify rows and columns in code and print them. If different, report it.
- Custom data: a local JSONL with instruction, context (may be empty), response.
  category is optional.
 
Data steps, printing row counts and one sample after each:
1. Load raw data. Show shape, column types, 3 samples.
2. Explore: category counts, empty values, duplicates, text and token lengths.
3. Clean: drop empty instruction/response and exact duplicates.
4. Format into conversational prompt / completion pairs.
5. Drop examples over max_length tokens (do not silently truncate answers).
6. Shuffle with a fixed seed, take 1000, split 800 train / 100 val / 100 test.
Test data is never used in training or tuning.
 
## 5. Architecture and files
Flow: config -> data -> model -> train -> evaluate -> results
 
```
llm-finetune/
├── AGENTS.md
├── README.md
├── requirements.txt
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
    ├── test_config.py
    ├── test_data.py
    ├── test_model.py
    ├── test_train.py
    └── test_evaluate.py
```
 
Design rules: one responsibility per module, all settings in config.yaml,
type hints, plain functions (classes only where they help), no duplicated logic,
logic lives in src/ and the notebook only calls it, clear error messages.
 
Comments: short, simple, human. Explain why, not what each line does.
One-line docstring per public function.
 
## 6. Starting config
LoRA r=16, alpha=32, dropout=0.05, target q_proj k_proj v_proj o_proj.
QLoRA: nf4, double quantization, float16 compute.
Training: 1 epoch, batch 4, gradient accumulation 4, learning rate 2e-4,
max_length 512, gradient checkpointing, fp16=False, bf16=False, seed 42.
 
## 7. Colab notebook, one markdown explanation before each code cell
1. Check GPU (nvidia-smi)
2. Get the code (git clone, or upload a zip) and install requirements
3. Log in to Hugging Face with Colab Secrets
4. Mount Drive, set the results folder
5. Run GPU tests
6. Load and explore the dataset
7. Clean, format, split
8. Load tokenizer and base model
9. Baseline: evaluate the base model on the test set and save it
10. Add LoRA, print trainable vs total parameters
11. Train, showing train and validation loss
12. Plot the loss curve
13. Evaluate the fine-tuned model on the same test set
14. Show the comparison
15. Save the adapter to Drive
16. Restart, reload the adapter, run one prompt
Training must be able to resume from the last checkpoint on Drive.
 
## 8. Results to save
In results/<run_name>/ on Drive:
- config_used.yaml, versions.txt, data_report.json
- train_log.csv, loss_curve.png, run_summary.json (time, peak GPU memory,
  trainable parameters)
- metrics.json: test loss, perplexity, ROUGE-L, for base and fine-tuned
- comparison.csv: prompt, reference, base answer, fine-tuned answer
 
Compare fairly: same test rows, same quantization, same prompts, greedy decoding.
Report the numbers as they are, including if the fine-tuned model is worse.
 
## 9. Tests (pytest)
Normal tests run on CPU with tiny made-up data and a tiny model. Verify the tiny
model exists before using it. Mark GPU tests with @pytest.mark.gpu.
 
| Type | What to check |
|---|---|
| Unit | Config validation, cleaning, formatting, split sizes, metric maths |
| Negative | Missing column, empty data, bad config value, missing file |
| Data quality | No empty answers, no overlap between train, val and test |
| Integration | data -> model -> short train -> evaluate |
| Model | Only LoRA weights are trainable; frozen weights do not change |
| Save/reload | Reloaded adapter gives the same output |
| Reproducibility | Same seed gives the same split |
| GPU smoke | 4-bit load and a few training steps on T4 |
 
## 10. Workflow
1. Write a plan: files, function signatures, data flow, risks, open questions.
   STOP and wait for approval.
2. Build in order: config, data, model, train, evaluate, notebook, README.
3. After each module: write its tests, run them, fix, report, then continue.
4. If a test fails, fix the cause. Never weaken or delete a test to pass.
 
## 11. Done means
- All CPU tests pass, with real output shown.
- GPU tests and the notebook are marked "to be run by the user in Colab".
- README covers setup, model access, Colab steps, dataset facts, how to read
  results, and troubleshooting.
- No unused files, imports or dead code.

## 12. Git workflow
- Remote: https://github.com/muhammad-anas-15/LLM-Finetune.git (branch main).
- After a module is built and its tests pass, commit and push to origin main.
- Never add AI/assistant co-author lines or mention the assistant in commits.
- Only the user's Git author identity may appear in history.