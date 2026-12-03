"""Metric maths, generation and comparison table for evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from datasets import Dataset

from finetune.config import load_config
from finetune.data import format_and_filter
from finetune.evaluate import (
    build_comparison,
    evaluate_loss_ppl,
    evaluate_model,
    generate_predictions,
    rouge_l,
    save_comparison,
    save_metrics,
)
from finetune.model import load_base_model

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def make_config():
    base = load_config(CONFIG_PATH)
    return replace(
        base,
        model=replace(base.model, name=TINY_MODEL, fallback_name=TINY_MODEL, dtype="float32"),
        quantization=replace(base.quantization, enabled=False, load_in_4bit=False, compute_dtype="float32"),
        lora=replace(base.lora, r=4, alpha=8, dropout=0.0, target_modules=["q_proj", "v_proj"]),
        eval=replace(base.eval, max_new_tokens=8, batch_size=1),
    )


@pytest.fixture(scope="module")
def cfg():
    return make_config()


@pytest.fixture(scope="module")
def tiny_lm(cfg):
    return load_base_model(cfg.model, cfg.quantization)


def make_dataset(tiny_tokenizer, count: int = 2) -> Dataset:
    rows = [
        {
            "instruction": f"Question {index}",
            "context": f"Context {index}" if index % 2 else "",
            "response": f"Answer {index}",
            "category": "c",
        }
        for index in range(count)
    ]
    formatted, _ = format_and_filter(Dataset.from_list(rows), tiny_tokenizer, 128)
    return formatted


def test_rouge_l_identical_text_is_one() -> None:
    assert rouge_l(["the cat sat on the mat"], ["the cat sat on the mat"]) == pytest.approx(1.0)


def test_rouge_l_unrelated_text_is_zero() -> None:
    assert rouge_l(["abc"], ["xyz"]) == pytest.approx(0.0)


def test_rouge_l_length_mismatch() -> None:
    with pytest.raises(ValueError, match="predictions"):
        rouge_l(["a", "b"], ["a"])


def test_rouge_l_empty_predictions() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        rouge_l([], [])


def test_evaluate_loss_ppl(tiny_tokenizer, tiny_lm, cfg) -> None:
    dataset = make_dataset(tiny_tokenizer)
    result = evaluate_loss_ppl(tiny_lm, tiny_tokenizer, dataset, cfg.eval.batch_size)
    assert result["num_examples"] == 2
    assert result["tokens"] > 0
    assert 0 < result["loss"] < 100
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]))
    repeated = evaluate_loss_ppl(tiny_lm, tiny_tokenizer, dataset, cfg.eval.batch_size)
    assert repeated["loss"] == pytest.approx(result["loss"])


def test_evaluate_loss_ppl_batch_two_matches_batch_one(tiny_tokenizer, tiny_lm) -> None:
    dataset = make_dataset(tiny_tokenizer, count=4)
    one = evaluate_loss_ppl(tiny_lm, tiny_tokenizer, dataset, batch_size=1)
    two = evaluate_loss_ppl(tiny_lm, tiny_tokenizer, dataset, batch_size=2)
    assert two["loss"] == pytest.approx(one["loss"], rel=1e-4)
    assert two["tokens"] == one["tokens"]


def test_evaluate_loss_ppl_empty_dataset(tiny_lm, tiny_tokenizer) -> None:
    with pytest.raises(ValueError, match="empty dataset"):
        evaluate_loss_ppl(tiny_lm, tiny_tokenizer, Dataset.from_dict({"text": []}))


def test_evaluate_loss_ppl_bad_batch_size(tiny_lm, tiny_tokenizer) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_loss_ppl(tiny_lm, tiny_tokenizer, make_dataset(tiny_tokenizer), batch_size=0)


def test_generate_predictions(tiny_tokenizer, tiny_lm, cfg) -> None:
    dataset = make_dataset(tiny_tokenizer)
    predictions = generate_predictions(tiny_lm, tiny_tokenizer, dataset, cfg.eval.max_new_tokens)
    assert len(predictions) == len(dataset)
    assert all(isinstance(text, str) for text in predictions)


def test_generate_predictions_empty_dataset(tiny_lm, tiny_tokenizer) -> None:
    with pytest.raises(ValueError, match="empty dataset"):
        generate_predictions(tiny_lm, tiny_tokenizer, Dataset.from_dict({"text": []}), 8)


def test_evaluate_model_returns_metrics_and_predictions(tiny_tokenizer, tiny_lm, cfg) -> None:
    dataset = make_dataset(tiny_tokenizer)
    result = evaluate_model(tiny_lm, tiny_tokenizer, dataset, cfg)
    metrics = result["metrics"]
    assert set(metrics) == {"loss", "perplexity", "tokens", "num_examples", "rouge_l"}
    assert 0.0 <= metrics["rouge_l"] <= 1.0
    assert len(result["predictions"]) == len(dataset)


def test_build_comparison(tiny_tokenizer) -> None:
    dataset = make_dataset(tiny_tokenizer)
    comparison = build_comparison(dataset, ["base one", "base two"], ["tuned one", "tuned two"])
    assert list(comparison.columns) == ["prompt", "reference", "base answer", "fine-tuned answer"]
    assert comparison.loc[0, "prompt"] == dataset[0]["instruction"]
    assert comparison.loc[1, "prompt"] == f"{dataset[1]['instruction']}\n\nContext:\n{dataset[1]['context']}"
    assert comparison.loc[0, "reference"] == dataset[0]["response"]
    assert comparison.loc[1, "base answer"] == "base two"
    assert comparison.loc[1, "fine-tuned answer"] == "tuned two"


def test_build_comparison_length_mismatch(tiny_tokenizer) -> None:
    with pytest.raises(ValueError, match="same length"):
        build_comparison(make_dataset(tiny_tokenizer), ["only one"], ["a", "b"])


def test_save_metrics(tmp_path: Path) -> None:
    metrics = {"base": {"loss": 1.0}, "fine_tuned": {"loss": 0.9}}
    path = save_metrics(metrics, tmp_path / "out" / "metrics.json")
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == metrics


def test_save_comparison(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "prompt": ["p1"],
            "reference": ["r1"],
            "base answer": ["b1"],
            "fine-tuned answer": ["f1"],
        }
    )
    path = save_comparison(frame, tmp_path / "comparison.csv")
    assert path.is_file()
    loaded = pd.read_csv(path)
    assert list(loaded.columns) == list(frame.columns)
    assert loaded.loc[0, "fine-tuned answer"] == "f1"
