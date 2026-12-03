"""Test-set loss, perplexity, ROUGE-L and before/after comparison."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import AppConfig
from .data import build_user_content
from .model import build_prompt, generate

_ROUGE = None


def _rouge_metric():
    global _ROUGE
    if _ROUGE is None:
        import evaluate as evaluate_library

        _ROUGE = evaluate_library.load("rouge")
    return _ROUGE


def evaluate_loss_ppl(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Compute mean token loss and perplexity on the full formatted sequences."""
    if len(dataset) == 0:
        raise ValueError("cannot evaluate an empty dataset")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    model.eval()
    device = next(model.parameters()).device
    texts = list(dataset["text"])
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True)
            batch = {
                key: encoded[key].to(device) for key in ("input_ids", "attention_mask") if key in encoded
            }
            labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
            loss = model(**batch, labels=labels).loss
            tokens = int((labels != -100).sum())
            total_loss += float(loss) * tokens
            total_tokens += tokens
    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "tokens": total_tokens,
        "num_examples": len(texts),
    }


def generate_predictions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    max_new_tokens: int,
) -> list[str]:
    """Greedily generate one answer per test row."""
    if len(dataset) == 0:
        raise ValueError("cannot generate for an empty dataset")
    return [
        generate(model, tokenizer, build_prompt(tokenizer, row["instruction"], row["context"]), max_new_tokens)
        for row in dataset
    ]


def rouge_l(predictions: list[str], references: list[str]) -> float:
    """Return the mean ROUGE-L F-measure of predictions against references."""
    if not predictions:
        raise ValueError("predictions must not be empty")
    if len(predictions) != len(references):
        raise ValueError(f"got {len(predictions)} predictions but {len(references)} references")
    result = _rouge_metric().compute(
        predictions=predictions, references=references, use_stemmer=False
    )
    return float(result["rougeL"])


def evaluate_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Evaluate loss, perplexity, ROUGE-L and keep the predictions."""
    scores = evaluate_loss_ppl(model, tokenizer, dataset, cfg.eval.batch_size)
    predictions = generate_predictions(model, tokenizer, dataset, cfg.eval.max_new_tokens)
    metrics = {**scores, "rouge_l": rouge_l(predictions, list(dataset["response"]))}
    return {"metrics": metrics, "predictions": predictions}


def build_comparison(
    dataset: Dataset,
    base_predictions: list[str],
    tuned_predictions: list[str],
) -> pd.DataFrame:
    """Build the prompt/reference/base/fine-tuned comparison table."""
    if not (len(dataset) == len(base_predictions) == len(tuned_predictions)):
        raise ValueError("dataset, base predictions and fine-tuned predictions must have the same length")
    rows = [
        {
            "prompt": build_user_content(row["instruction"], row["context"]),
            "reference": row["response"],
            "base answer": base,
            "fine-tuned answer": tuned,
        }
        for row, base, tuned in zip(dataset, base_predictions, tuned_predictions)
    ]
    return pd.DataFrame(rows, columns=["prompt", "reference", "base answer", "fine-tuned answer"])


def save_metrics(metrics: dict[str, Any], path: str | Path) -> Path:
    """Write metrics.json."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out_path


def save_comparison(comparison: pd.DataFrame, path: str | Path) -> Path:
    """Write comparison.csv."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_path, index=False)
    return out_path
