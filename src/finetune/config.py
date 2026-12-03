"""Load config.yaml into frozen dataclasses and validate every setting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, NoReturn

import yaml

DTYPES = ("float16", "bfloat16", "float32")
QUANT_TYPES = ("nf4", "fp4")
BIAS_OPTIONS = ("none", "all", "lora_only")
SECTIONS = ("model", "data", "quantization", "lora", "train", "eval", "run")


@dataclass(frozen=True)
class ModelConfig:
    """Model name, dtype and tokenizer behaviour."""

    name: str
    fallback_name: str
    dtype: str
    trust_remote_code: bool


@dataclass(frozen=True)
class DataConfig:
    """Dataset source, splitting and length limit."""

    dataset_name: str | None
    local_jsonl: str | None
    num_samples: int
    train_size: int
    val_size: int
    test_size: int
    max_length: int
    seed: int


@dataclass(frozen=True)
class QuantConfig:
    """QLoRA 4-bit loading settings."""

    enabled: bool
    load_in_4bit: bool
    quant_type: str
    double_quant: bool
    compute_dtype: str


@dataclass(frozen=True)
class LoraConfig:
    """LoRA adapter settings."""

    enabled: bool
    r: int
    alpha: int
    dropout: float
    target_modules: list[str]
    bias: str


@dataclass(frozen=True)
class TrainConfig:
    """SFTTrainer settings."""

    epochs: float
    batch_size: int
    grad_accum: int
    lr: float
    seed: int
    gradient_checkpointing: bool
    fp16: bool
    bf16: bool
    logging_steps: int
    save_steps: int
    output_dir: str


@dataclass(frozen=True)
class EvalConfig:
    """Generation settings used for evaluation."""

    max_new_tokens: int
    batch_size: int


@dataclass(frozen=True)
class RunConfig:
    """Where results are written."""

    name: str
    results_dir: str


@dataclass(frozen=True)
class AppConfig:
    """Full experiment configuration."""

    model: ModelConfig
    data: DataConfig
    quantization: QuantConfig
    lora: LoraConfig
    train: TrainConfig
    eval: EvalConfig
    run: RunConfig


def _fail(errors: list[str]) -> NoReturn:
    details = "\n".join(f"- {error}" for error in errors)
    raise ValueError(f"Invalid configuration:\n{details}")


def _load_section(cls: type, raw: Any, path: str, errors: list[str]) -> Any:
    if not isinstance(raw, Mapping):
        errors.append(f"{path} must be a mapping")
        return None
    names = tuple(field.name for field in fields(cls))
    for name in names:
        if name not in raw:
            errors.append(f"{path}.{name} is missing")
    for key in raw:
        if key not in names:
            errors.append(f"{path}.{key} is not a known setting")
    if any(name not in raw for name in names) or any(key not in names for key in raw):
        return None
    return cls(**{name: raw[name] for name in names})


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate(cfg: AppConfig) -> list[str]:
    errors: list[str] = []
    model = cfg.model
    data = cfg.data
    quant = cfg.quantization
    lora = cfg.lora
    train = cfg.train
    ev = cfg.eval
    run = cfg.run

    if not _is_text(model.name):
        errors.append("model.name must be a non-empty string")
    if not _is_text(model.fallback_name):
        errors.append("model.fallback_name must be a non-empty string")
    if model.dtype not in DTYPES:
        errors.append(f"model.dtype must be one of {DTYPES}")
    if not _is_bool(model.trust_remote_code):
        errors.append("model.trust_remote_code must be true or false")

    sources = [
        name
        for name, value in (
            ("data.dataset_name", data.dataset_name),
            ("data.local_jsonl", data.local_jsonl),
        )
        if value is not None
    ]
    if len(sources) != 1:
        errors.append("set exactly one of data.dataset_name or data.local_jsonl")
    elif not _is_text(data.dataset_name if sources[0] == "data.dataset_name" else data.local_jsonl):
        errors.append(f"{sources[0]} must be a non-empty string")

    for name, value in (
        ("data.num_samples", data.num_samples),
        ("data.train_size", data.train_size),
        ("data.val_size", data.val_size),
        ("data.test_size", data.test_size),
        ("data.max_length", data.max_length),
    ):
        if not _is_int(value) or value <= 0:
            errors.append(f"{name} must be a positive integer")
    if not _is_int(data.seed):
        errors.append("data.seed must be an integer")
    elif data.seed < 0:
        errors.append("data.seed must be zero or greater")
    if all(_is_int(value) and value > 0 for value in (data.num_samples, data.train_size, data.val_size, data.test_size)):
        total = data.train_size + data.val_size + data.test_size
        if total != data.num_samples:
            errors.append(
                "data.train_size + data.val_size + data.test_size must equal "
                f"data.num_samples (got {total} vs {data.num_samples})"
            )

    for name, value in (
        ("quantization.enabled", quant.enabled),
        ("quantization.load_in_4bit", quant.load_in_4bit),
        ("quantization.double_quant", quant.double_quant),
    ):
        if not _is_bool(value):
            errors.append(f"{name} must be true or false")
    if quant.quant_type not in QUANT_TYPES:
        errors.append(f"quantization.quant_type must be one of {QUANT_TYPES}")
    if quant.compute_dtype not in DTYPES:
        errors.append(f"quantization.compute_dtype must be one of {DTYPES}")
    if quant.enabled is True and quant.load_in_4bit is False:
        errors.append("quantization.load_in_4bit must be true when quantization.enabled is true")

    if not _is_bool(lora.enabled):
        errors.append("lora.enabled must be true or false")
    for name, value in (("lora.r", lora.r), ("lora.alpha", lora.alpha)):
        if not _is_int(value) or value <= 0:
            errors.append(f"{name} must be a positive integer")
    if not _is_number(lora.dropout) or not 0.0 <= lora.dropout < 1.0:
        errors.append("lora.dropout must be a number in [0, 1)")
    modules = lora.target_modules
    if not isinstance(modules, list) or not modules:
        errors.append("lora.target_modules must be a non-empty list")
    elif any(not _is_text(module) for module in modules):
        errors.append("lora.target_modules must contain non-empty strings")
    elif len(set(modules)) != len(modules):
        errors.append("lora.target_modules must not contain duplicates")
    if lora.bias not in BIAS_OPTIONS:
        errors.append(f"lora.bias must be one of {BIAS_OPTIONS}")

    if not _is_number(train.epochs) or train.epochs <= 0:
        errors.append("train.epochs must be a positive number")
    for name, value in (
        ("train.batch_size", train.batch_size),
        ("train.grad_accum", train.grad_accum),
        ("train.logging_steps", train.logging_steps),
        ("train.save_steps", train.save_steps),
    ):
        if not _is_int(value) or value <= 0:
            errors.append(f"{name} must be a positive integer")
    if not _is_number(train.lr) or train.lr <= 0:
        errors.append("train.lr must be a positive number")
    if not _is_int(train.seed):
        errors.append("train.seed must be an integer")
    elif train.seed < 0:
        errors.append("train.seed must be zero or greater")
    for name, value in (
        ("train.gradient_checkpointing", train.gradient_checkpointing),
        ("train.fp16", train.fp16),
        ("train.bf16", train.bf16),
    ):
        if not _is_bool(value):
            errors.append(f"{name} must be true or false")
    if train.fp16 is True and train.bf16 is True:
        errors.append("train.fp16 and train.bf16 cannot both be true")
    if not _is_text(train.output_dir):
        errors.append("train.output_dir must be a non-empty string")

    for name, value in (
        ("eval.max_new_tokens", ev.max_new_tokens),
        ("eval.batch_size", ev.batch_size),
    ):
        if not _is_int(value) or value <= 0:
            errors.append(f"{name} must be a positive integer")

    if not _is_text(run.name):
        errors.append("run.name must be a non-empty string")
    if not _is_text(run.results_dir):
        errors.append("run.results_dir must be a non-empty string")

    return errors


def _parse(raw: Mapping[str, Any]) -> AppConfig:
    errors: list[str] = []
    for section in SECTIONS:
        if section not in raw:
            errors.append(f"{section} section is missing")
    for key in raw:
        if key not in SECTIONS:
            errors.append(f"unknown top-level section {key!r}")
    if errors:
        _fail(errors)

    cfg = AppConfig(
        model=_load_section(ModelConfig, raw["model"], "model", errors),
        data=_load_section(DataConfig, raw["data"], "data", errors),
        quantization=_load_section(QuantConfig, raw["quantization"], "quantization", errors),
        lora=_load_section(LoraConfig, raw["lora"], "lora", errors),
        train=_load_section(TrainConfig, raw["train"], "train", errors),
        eval=_load_section(EvalConfig, raw["eval"], "eval", errors),
        run=_load_section(RunConfig, raw["run"], "run", errors),
    )
    if errors:
        _fail(errors)

    errors = _validate(cfg)
    if errors:
        _fail(errors)
    return cfg


def _apply_overrides(raw: dict[str, Any], overrides: Mapping[str, Any]) -> None:
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        if len(parts) != 2:
            raise ValueError(f"Override {dotted!r} must look like 'section.field'")
        section, field = parts
        if section not in SECTIONS or not isinstance(raw.get(section), Mapping):
            raise ValueError(f"Override section {section!r} does not exist")
        raw[section] = {**raw[section], field: value}


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> AppConfig:
    """Read a YAML file, apply optional dotted overrides and validate it."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML: {exc}") from exc
    if raw is None:
        raise ValueError(f"{path} is empty")
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    raw = {key: dict(value) if isinstance(value, Mapping) else value for key, value in raw.items()}
    if overrides:
        _apply_overrides(raw, overrides)
    return _parse(raw)


def to_dict(cfg: AppConfig) -> dict[str, Any]:
    """Return the configuration as a plain nested dict for saving."""
    return asdict(cfg)
