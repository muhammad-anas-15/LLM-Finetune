"""SFTTrainer setup, training loop and run artifacts."""

from __future__ import annotations

import json
import platform
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from datasets import DatasetDict
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

from .config import AppConfig, to_dict
from .data import save_report
from .model import count_parameters

PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "peft",
    "bitsandbytes",
    "trl",
    "accelerate",
    "evaluate",
    "rouge_score",
    "pandas",
    "matplotlib",
    "PyYAML",
    "pytest",
)


def build_sft_config(cfg: AppConfig) -> SFTConfig:
    """Translate the app config into trl's SFTConfig."""
    return SFTConfig(
        output_dir=cfg.train.output_dir,
        num_train_epochs=cfg.train.epochs,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.eval.batch_size,
        gradient_accumulation_steps=cfg.train.grad_accum,
        learning_rate=cfg.train.lr,
        optim="adamw_torch",
        max_length=cfg.data.max_length,
        dataset_text_field="text",
        completion_only_loss=False,
        packing=False,
        logging_steps=cfg.train.logging_steps,
        save_strategy="steps",
        save_steps=cfg.train.save_steps,
        eval_strategy="epoch",
        report_to="none",
        activation_checkpointing=cfg.train.gradient_checkpointing,
        fp16=cfg.train.fp16,
        bf16=cfg.train.bf16,
        seed=cfg.train.seed,
        data_seed=cfg.train.seed,
    )


def last_checkpoint(output_dir: str | Path) -> str | None:
    """Return the highest numbered checkpoint-* folder, or None."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if path.is_dir() and step.isdigit():
            checkpoints.append((int(step), path))
    if not checkpoints:
        return None
    return str(max(checkpoints, key=lambda item: item[0])[1])


def train(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    datasets: DatasetDict,
    cfg: AppConfig,
    resume_from_checkpoint: str | None = None,
) -> tuple[SFTTrainer, list[dict[str, Any]], dict[str, Any]]:
    """Train with SFTTrainer and return the trainer, log history and run summary."""
    sft_config = build_sft_config(cfg)
    if cfg.train.gradient_checkpointing:
        model.config.use_cache = False
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        processing_class=tokenizer,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    elapsed = time.perf_counter() - started
    peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    summary = {
        "train_seconds": round(elapsed, 2),
        "peak_gpu_memory_gb": round(peak_gpu_gb, 3),
        "global_steps": int(result.global_step),
        "training_loss": float(result.training_loss),
        "epochs": float(sft_config.num_train_epochs),
        **count_parameters(model),
    }
    return trainer, list(trainer.state.log_history), summary


def plot_loss_curve(log_history: list[dict[str, Any]], path: str | Path) -> None:
    """Plot train and validation loss over steps and save a PNG."""
    train_points = [(entry["step"], entry["loss"]) for entry in log_history if "loss" in entry and "step" in entry]
    eval_points = [
        (entry["step"], entry["eval_loss"]) for entry in log_history if "eval_loss" in entry and "step" in entry
    ]
    figure, axis = plt.subplots(figsize=(7, 4))
    if train_points:
        steps, losses = zip(*train_points)
        axis.plot(steps, losses, label="train loss")
    if eval_points:
        steps, losses = zip(*eval_points)
        axis.plot(steps, losses, marker="o", label="validation loss")
    axis.set_xlabel("step")
    axis.set_ylabel("loss")
    axis.set_title("Training loss")
    axis.grid(alpha=0.3)
    if train_points or eval_points:
        axis.legend()
    figure.tight_layout()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def package_versions() -> str:
    """Return installed package versions as text for versions.txt."""
    lines = [f"python={platform.python_version()}", f"platform={platform.platform()}"]
    for name in PACKAGES:
        try:
            lines.append(f"{name}={version(name)}")
        except PackageNotFoundError:
            lines.append(f"{name}=not installed")
    return "\n".join(lines) + "\n"


def save_run_artifacts(
    cfg: AppConfig,
    data_report: dict[str, Any],
    log_history: list[dict[str, Any]],
    run_summary: dict[str, Any],
    results_dir: str | Path,
) -> Path:
    """Write config, versions, data report, log CSV, loss curve and run summary."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.yaml").write_text(
        yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8"
    )
    (out_dir / "versions.txt").write_text(package_versions(), encoding="utf-8")
    save_report(data_report, out_dir)
    pd.DataFrame(log_history).to_csv(out_dir / "train_log.csv", index=False)
    plot_loss_curve(log_history, out_dir / "loss_curve.png")
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    return out_dir
