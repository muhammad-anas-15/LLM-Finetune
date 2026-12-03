"""SFT config, short CPU training run, resume, loss curve and artifacts."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from datasets import Dataset, DatasetDict

from finetune.config import load_config
from finetune.data import format_and_filter
from finetune.evaluate import evaluate_model
from finetune.model import attach_lora, count_parameters, load_base_model, load_tokenizer
from finetune.train import (
    build_sft_config,
    last_checkpoint,
    package_versions,
    plot_loss_curve,
    save_run_artifacts,
    train,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def make_config(tmp_path: Path):
    base = load_config(CONFIG_PATH)
    return replace(
        base,
        model=replace(base.model, name=TINY_MODEL, fallback_name=TINY_MODEL, dtype="float32"),
        data=replace(base.data, num_samples=8, train_size=6, val_size=1, test_size=1, max_length=128),
        quantization=replace(base.quantization, enabled=False, load_in_4bit=False, compute_dtype="float32"),
        lora=replace(base.lora, r=4, alpha=8, dropout=0.0, target_modules=["q_proj", "v_proj"]),
        train=replace(
            base.train,
            epochs=1,
            batch_size=1,
            grad_accum=1,
            lr=0.001,
            gradient_checkpointing=False,
            logging_steps=1,
            save_steps=2,
            output_dir=str(tmp_path / "checkpoints"),
        ),
        eval=replace(base.eval, max_new_tokens=8, batch_size=1),
        run=replace(base.run, name="test-run", results_dir=str(tmp_path / "results")),
    )


def make_datasets(tiny_tokenizer) -> DatasetDict:
    rows = [
        {"instruction": f"Question {index}", "context": "", "response": f"Answer {index}", "category": "c"}
        for index in range(8)
    ]
    formatted, _ = format_and_filter(Dataset.from_list(rows), tiny_tokenizer, 128)
    return DatasetDict({"train": formatted.select(range(6)), "val": formatted.select(range(6, 8))})


def test_build_sft_config_maps_settings() -> None:
    cfg = load_config(CONFIG_PATH)
    sft = build_sft_config(cfg)
    assert sft.output_dir == cfg.train.output_dir
    assert sft.num_train_epochs == cfg.train.epochs
    assert sft.per_device_train_batch_size == cfg.train.batch_size
    assert sft.per_device_eval_batch_size == cfg.eval.batch_size
    assert sft.gradient_accumulation_steps == cfg.train.grad_accum
    assert sft.learning_rate == pytest.approx(cfg.train.lr)
    assert sft.max_length == cfg.data.max_length
    assert sft.dataset_text_field == "text"
    assert sft.completion_only_loss is False
    assert sft.eval_strategy == "epoch"
    assert sft.report_to == []
    assert sft.activation_checkpointing is True
    assert sft.seed == cfg.train.seed


def test_last_checkpoint_picks_highest(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-2").mkdir()
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-x").mkdir()
    assert last_checkpoint(tmp_path) == str(tmp_path / "checkpoint-10")
    assert last_checkpoint(tmp_path / "missing") is None
    (tmp_path / "checkpoint-2").rmdir()
    (tmp_path / "checkpoint-10").rmdir()
    assert last_checkpoint(tmp_path) is None


def test_package_versions_mentions_torch() -> None:
    text = package_versions()
    assert "python=" in text
    assert "torch=" in text


def test_plot_loss_curve_writes_png(tmp_path: Path) -> None:
    history = [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.5}, {"step": 2, "eval_loss": 1.8}]
    path = tmp_path / "plot" / "loss_curve.png"
    plot_loss_curve(history, path)
    assert path.is_file()
    assert path.stat().st_size > 0


def test_short_training_run_and_resume(tiny_tokenizer, tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    tokenizer = load_tokenizer(cfg.model)
    model = attach_lora(load_base_model(cfg.model, cfg.quantization), cfg.lora)
    datasets = make_datasets(tiny_tokenizer)

    trainer, history, summary = train(model, tokenizer, datasets, cfg)
    assert trainer.state.global_step >= 1
    assert any("loss" in entry for entry in history)
    assert any("eval_loss" in entry for entry in history)
    assert summary["global_steps"] == trainer.state.global_step
    assert summary["trainable"] < summary["total"]
    assert summary["peak_gpu_memory_gb"] == 0.0
    assert summary["train_seconds"] >= 0.0
    stats = count_parameters(model)
    assert summary["trainable"] == stats["trainable"]

    evaluation = evaluate_model(model, tokenizer, datasets["val"], cfg)
    assert evaluation["metrics"]["perplexity"] > 1.0
    assert 0.0 <= evaluation["metrics"]["rouge_l"] <= 1.0
    assert len(evaluation["predictions"]) == len(datasets["val"])

    checkpoint = last_checkpoint(cfg.train.output_dir)
    assert checkpoint is not None
    checkpoints = sorted(
        Path(cfg.train.output_dir).glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1])
    )
    assert checkpoint == str(checkpoints[-1])
    resumed, _, resumed_summary = train(
        model, tokenizer, datasets, cfg, resume_from_checkpoint=str(checkpoints[0])
    )
    assert resumed.state.global_step == trainer.state.global_step
    assert resumed_summary["global_steps"] == summary["global_steps"]


def test_save_run_artifacts(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    data_report = {"raw": {"rows": 8}, "split": {"train": 6, "val": 1, "test": 1}}
    history = [{"step": 1, "loss": 2.0}, {"step": 1, "eval_loss": 1.9}]
    summary = {"train_seconds": 1.0, "peak_gpu_memory_gb": 0.0, "trainable": 10, "total": 100}

    out_dir = save_run_artifacts(cfg, data_report, history, summary, cfg.run.results_dir)
    for name in (
        "config_used.yaml",
        "versions.txt",
        "data_report.json",
        "train_log.csv",
        "loss_curve.png",
        "run_summary.json",
    ):
        assert (out_dir / name).is_file(), name

    saved_config = yaml.safe_load((out_dir / "config_used.yaml").read_text(encoding="utf-8"))
    assert saved_config["run"]["name"] == "test-run"
    assert json.loads((out_dir / "data_report.json").read_text(encoding="utf-8")) == data_report
    assert json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8")) == summary
