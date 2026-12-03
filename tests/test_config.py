"""Config loading, validation and negative cases."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from finetune.config import AppConfig, load_config, to_dict

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


@pytest.fixture()
def raw() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def expect_error(path: Path, *fragments: str) -> str:
    with pytest.raises(ValueError) as excinfo:
        load_config(path)
    message = str(excinfo.value)
    for fragment in fragments:
        assert fragment in message, f"{fragment!r} not in {message!r}"
    return message


def test_repo_config_loads() -> None:
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, AppConfig)
    assert cfg.model.name == "meta-llama/Llama-3.2-1B-Instruct"
    assert cfg.model.fallback_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.data.dataset_name == "databricks/databricks-dolly-15k"
    assert cfg.data.local_jsonl is None
    assert cfg.run.name == "llama32-1b-qlora-dolly1k"


def test_starting_values_match_agents_md() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg.lora.r == 16
    assert cfg.lora.alpha == 32
    assert cfg.lora.dropout == 0.05
    assert cfg.lora.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert cfg.quantization.enabled is True
    assert cfg.quantization.quant_type == "nf4"
    assert cfg.quantization.double_quant is True
    assert cfg.quantization.compute_dtype == "float16"
    assert cfg.train.epochs == 1
    assert cfg.train.batch_size == 4
    assert cfg.train.grad_accum == 4
    assert cfg.train.lr == pytest.approx(0.0002)
    assert cfg.data.max_length == 512
    assert cfg.train.gradient_checkpointing is True
    assert cfg.train.fp16 is False
    assert cfg.train.bf16 is False
    assert cfg.train.seed == 42
    assert cfg.data.seed == 42
    assert cfg.eval.max_new_tokens == 256


def test_overrides_are_applied() -> None:
    cfg = load_config(CONFIG_PATH, overrides={"run.results_dir": "/content/drive/results"})
    assert cfg.run.results_dir == "/content/drive/results"


def test_override_with_unknown_field_fails() -> None:
    with pytest.raises(ValueError, match="train.lr_typo"):
        load_config(CONFIG_PATH, overrides={"train.lr_typo": 1e-4})


def test_override_with_unknown_section_fails() -> None:
    with pytest.raises(ValueError, match="nope"):
        load_config(CONFIG_PATH, overrides={"nope.field": 1})


def test_override_key_must_be_dotted() -> None:
    with pytest.raises(ValueError, match="section.field"):
        load_config(CONFIG_PATH, overrides={"results_dir": "x"})


def test_to_dict_round_trips(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    data = to_dict(cfg)
    assert data["model"]["name"] == cfg.model.name
    assert data["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert data["data"]["max_length"] == 512
    again = write_config(tmp_path, data)
    assert to_dict(load_config(again)) == data


def test_config_is_frozen() -> None:
    cfg = load_config(CONFIG_PATH)
    with pytest.raises(FrozenInstanceError):
        cfg.run.name = "changed"


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_empty_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    expect_error(path, "is empty")


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("model: [unclosed\n", encoding="utf-8")
    expect_error(path, "not valid YAML")


def test_non_mapping_top_level_raises(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    expect_error(path, "mapping at the top level")


def test_missing_section_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    del raw["lora"]
    expect_error(write_config(tmp_path, raw), "lora section is missing")


def test_unknown_section_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["extras"] = {}
    expect_error(write_config(tmp_path, raw), "unknown top-level section")


def test_missing_field_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    del raw["train"]["lr"]
    expect_error(write_config(tmp_path, raw), "train.lr is missing")


def test_unknown_field_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["train"]["lr_typo"] = 0.1
    expect_error(write_config(tmp_path, raw), "train.lr_typo is not a known setting")


def test_split_sizes_must_sum_to_num_samples(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["data"]["val_size"] = 99
    expect_error(write_config(tmp_path, raw), "must equal data.num_samples", "999 vs 1000")


def test_split_size_must_be_positive(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["data"]["train_size"] = 800
    raw["data"]["val_size"] = 0
    raw["data"]["test_size"] = 100
    raw["data"]["num_samples"] = 900
    expect_error(write_config(tmp_path, raw), "data.val_size must be a positive integer")


def test_bad_model_dtype_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["model"]["dtype"] = "float64"
    expect_error(write_config(tmp_path, raw), "model.dtype")


def test_bad_quant_type_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["quantization"]["quant_type"] = "int4"
    expect_error(write_config(tmp_path, raw), "quantization.quant_type")


def test_quant_enabled_requires_4bit(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["quantization"]["load_in_4bit"] = False
    expect_error(write_config(tmp_path, raw), "quantization.load_in_4bit must be true")


def test_int_field_rejects_bool(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["train"]["batch_size"] = True
    expect_error(write_config(tmp_path, raw), "train.batch_size must be a positive integer")


def test_fp16_and_bf16_conflict(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["train"]["fp16"] = True
    raw["train"]["bf16"] = True
    expect_error(write_config(tmp_path, raw), "fp16 and train.bf16 cannot both be true")


@pytest.mark.parametrize("value", [0, -0.1])
def test_lr_must_be_positive(tmp_path: Path, raw: dict, value: float) -> None:
    raw = copy.deepcopy(raw)
    raw["train"]["lr"] = value
    expect_error(write_config(tmp_path, raw), "train.lr must be a positive number")


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_dropout_range(tmp_path: Path, raw: dict, value: float) -> None:
    raw = copy.deepcopy(raw)
    raw["lora"]["dropout"] = value
    expect_error(write_config(tmp_path, raw), "lora.dropout")


def test_target_modules_cannot_be_empty(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["lora"]["target_modules"] = []
    expect_error(write_config(tmp_path, raw), "lora.target_modules must be a non-empty list")


def test_target_modules_cannot_have_duplicates(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["lora"]["target_modules"] = ["q_proj", "q_proj"]
    expect_error(write_config(tmp_path, raw), "must not contain duplicates")


def test_bad_lora_bias_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["lora"]["bias"] = "alll"
    expect_error(write_config(tmp_path, raw), "lora.bias")


def test_exactly_one_data_source(tmp_path: Path, raw: dict) -> None:
    both = copy.deepcopy(raw)
    both["data"]["local_jsonl"] = "custom.jsonl"
    expect_error(write_config(tmp_path, both), "set exactly one of data.dataset_name or data.local_jsonl")

    neither = copy.deepcopy(raw)
    neither["data"]["dataset_name"] = None
    expect_error(write_config(tmp_path, neither), "set exactly one of data.dataset_name or data.local_jsonl")


def test_negative_seed_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["data"]["seed"] = -1
    expect_error(write_config(tmp_path, raw), "data.seed must be zero or greater")


def test_zero_epochs_raises(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["train"]["epochs"] = 0
    expect_error(write_config(tmp_path, raw), "train.epochs must be a positive number")


def test_all_errors_are_reported_together(tmp_path: Path, raw: dict) -> None:
    raw = copy.deepcopy(raw)
    raw["train"]["batch_size"] = 0
    raw["data"]["max_length"] = 0
    expect_error(
        write_config(tmp_path, raw),
        "train.batch_size must be a positive integer",
        "data.max_length must be a positive integer",
    )
