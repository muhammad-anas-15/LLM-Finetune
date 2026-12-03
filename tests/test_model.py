"""Tokenizer, model loading, LoRA behaviour, generation and reload."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import BitsAndBytesConfig

from finetune.config import LoraConfig as LoraSettings
from finetune.config import ModelConfig, QuantConfig
from finetune.model import (
    attach_lora,
    build_prompt,
    build_quant_config,
    count_parameters,
    generate,
    load_adapter,
    load_base_model,
    load_tokenizer,
    save_adapter,
    torch_dtype,
)

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture()
def model_cfg() -> ModelConfig:
    return ModelConfig(
        name=TINY_MODEL,
        fallback_name=TINY_MODEL,
        dtype="float32",
        trust_remote_code=False,
    )


@pytest.fixture()
def quant_off() -> QuantConfig:
    return QuantConfig(
        enabled=False,
        load_in_4bit=False,
        quant_type="nf4",
        double_quant=True,
        compute_dtype="float32",
    )


@pytest.fixture()
def lora_cfg() -> LoraSettings:
    return LoraSettings(
        enabled=True,
        r=4,
        alpha=8,
        dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )


@pytest.fixture()
def base_model(model_cfg: ModelConfig, quant_off: QuantConfig):
    return load_base_model(model_cfg, quant_off)


def test_torch_dtype_mapping() -> None:
    assert torch_dtype("float16") is torch.float16
    assert torch_dtype("bfloat16") is torch.bfloat16
    assert torch_dtype("float32") is torch.float32
    with pytest.raises(ValueError, match="unsupported model dtype"):
        torch_dtype("float64")


def test_load_tokenizer_has_pad_token(model_cfg: ModelConfig) -> None:
    tokenizer = load_tokenizer(model_cfg)
    assert tokenizer.pad_token is not None
    assert tokenizer.chat_template


def test_load_base_model_is_float32(base_model) -> None:
    assert next(base_model.parameters()).dtype == torch.float32
    assert sum(param.numel() for param in base_model.parameters()) > 0
    assert "llama" in base_model.config.model_type


def test_count_parameters_without_lora(base_model) -> None:
    stats = count_parameters(base_model)
    assert stats["total"] > 0
    assert stats["trainable"] == stats["total"]
    assert stats["trainable_pct"] == 100.0


def test_attach_lora_makes_only_adapters_trainable(base_model, lora_cfg: LoraSettings) -> None:
    tuned = attach_lora(base_model, lora_cfg)
    assert isinstance(tuned, PeftModel)
    stats = count_parameters(tuned)
    assert 0 < stats["trainable"] < stats["total"]
    assert 0 < stats["trainable_pct"] < 100

    trainable_names = [name for name, param in tuned.named_parameters() if param.requires_grad]
    frozen_names = [name for name, param in tuned.named_parameters() if not param.requires_grad]
    assert trainable_names and all("lora_" in name for name in trainable_names)
    assert frozen_names and all("lora_" not in name for name in frozen_names)


def test_attach_lora_rejects_missing_target(base_model) -> None:
    cfg = LoraSettings(
        enabled=True,
        r=4,
        alpha=8,
        dropout=0.0,
        target_modules=["definitely_missing_proj"],
        bias="none",
    )
    with pytest.raises(ValueError, match="definitely_missing_proj"):
        attach_lora(base_model, cfg)


def test_attach_lora_disabled_returns_same_model(base_model) -> None:
    cfg = LoraSettings(
        enabled=False,
        r=4,
        alpha=8,
        dropout=0.0,
        target_modules=["q_proj"],
        bias="none",
    )
    assert attach_lora(base_model, cfg) is base_model


def test_frozen_weights_do_not_change_after_step(base_model, lora_cfg: LoraSettings, tiny_tokenizer) -> None:
    q_proj = base_model.model.layers[0].self_attn.q_proj
    before = q_proj.weight.detach().clone()
    tuned = attach_lora(base_model, lora_cfg)
    tuned.train()

    batch = tiny_tokenizer("Hello world", return_tensors="pt")
    loss = tuned(**batch, labels=batch["input_ids"]).loss
    loss.backward()

    assert q_proj.weight.grad is None
    assert torch.equal(q_proj.weight.detach(), before)
    assert any(param.grad is not None for param in tuned.parameters() if param.requires_grad)


def test_generate_is_deterministic(base_model, tiny_tokenizer) -> None:
    prompt = build_prompt(tiny_tokenizer, "Say hi", "")
    first = generate(base_model, tiny_tokenizer, prompt, 8)
    second = generate(base_model, tiny_tokenizer, prompt, 8)
    assert isinstance(first, str)
    assert first == second
    assert base_model.training is False


def test_generate_rejects_bad_max_tokens(base_model, tiny_tokenizer) -> None:
    with pytest.raises(ValueError, match="max_new_tokens"):
        generate(base_model, tiny_tokenizer, "prompt", 0)


def test_build_prompt_contains_instruction_and_context(tiny_tokenizer) -> None:
    prompt = build_prompt(tiny_tokenizer, "Answer this", "Some context")
    assert "Answer this" in prompt
    assert "Context:\nSome context" in prompt


def test_save_and_reload_adapter_same_output(
    model_cfg: ModelConfig,
    quant_off: QuantConfig,
    lora_cfg: LoraSettings,
    tiny_tokenizer,
    tmp_path: Path,
) -> None:
    tuned = attach_lora(load_base_model(model_cfg, quant_off), lora_cfg)
    prompt = build_prompt(tiny_tokenizer, "Hello", "")
    expected = generate(tuned, tiny_tokenizer, prompt, 8)

    adapter_dir = tmp_path / "adapter"
    save_adapter(tuned, adapter_dir)
    assert (adapter_dir / "adapter_config.json").is_file()

    reloaded = load_adapter(load_base_model(model_cfg, quant_off), adapter_dir)
    assert generate(reloaded, tiny_tokenizer, prompt, 8) == expected


def test_save_adapter_requires_peft_model(base_model, tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="PeftModel"):
        save_adapter(base_model, tmp_path / "adapter")


def test_load_adapter_missing_folder(base_model, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        load_adapter(base_model, tmp_path / "missing")


def test_build_quant_config(quant_off: QuantConfig) -> None:
    assert build_quant_config(quant_off) is None
    cfg = QuantConfig(
        enabled=True,
        load_in_4bit=True,
        quant_type="nf4",
        double_quant=True,
        compute_dtype="float16",
    )
    bnb = build_quant_config(cfg)
    assert isinstance(bnb, BitsAndBytesConfig)
    assert bnb.load_in_4bit is True
    assert bnb.bnb_4bit_quant_type == "nf4"
    assert bnb.bnb_4bit_use_double_quant is True
    assert bnb.bnb_4bit_compute_dtype == torch.float16


@pytest.mark.gpu
def test_4bit_load_and_step_on_gpu(tiny_tokenizer) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    model_cfg = ModelConfig(name=TINY_MODEL, fallback_name=TINY_MODEL, dtype="float16", trust_remote_code=False)
    quant = QuantConfig(
        enabled=True,
        load_in_4bit=True,
        quant_type="nf4",
        double_quant=True,
        compute_dtype="float16",
    )
    lora_cfg = LoraSettings(
        enabled=True,
        r=4,
        alpha=8,
        dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    tuned = attach_lora(load_base_model(model_cfg, quant), lora_cfg)
    batch = tiny_tokenizer("Hello world", return_tensors="pt").to(next(tuned.parameters()).device)
    tuned.train()
    loss = tuned(**batch, labels=batch["input_ids"]).loss
    loss.backward()
    assert torch.isfinite(loss)
