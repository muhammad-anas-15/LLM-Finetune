"""Tokenizer, base model loading, LoRA adapters, generation and reload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .config import LoraConfig, ModelConfig, QuantConfig
from .data import build_user_content

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def torch_dtype(name: str) -> torch.dtype:
    """Map a config dtype string to the matching torch dtype."""
    try:
        return _DTYPES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported model dtype {name!r}; choose from {tuple(_DTYPES)}") from exc


def load_tokenizer(cfg: ModelConfig) -> PreTrainedTokenizerBase:
    """Load the tokenizer and give it a pad token so batching cannot fail."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.name, trust_remote_code=cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(f"{cfg.name} tokenizer has neither a pad token nor an eos token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_quant_config(cfg: QuantConfig) -> BitsAndBytesConfig | None:
    """Build the 4-bit BitsAndBytes config, or None when quantization is off."""
    if not cfg.enabled or not cfg.load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.quant_type,
        bnb_4bit_use_double_quant=cfg.double_quant,
        bnb_4bit_compute_dtype=torch_dtype(cfg.compute_dtype),
    )


def load_base_model(cfg: ModelConfig, quant: QuantConfig) -> PreTrainedModel:
    """Load the causal LM, quantized on GPU when requested."""
    kwargs: dict[str, Any] = {
        "dtype": torch_dtype(cfg.dtype),
        "trust_remote_code": cfg.trust_remote_code,
    }
    quant_config = build_quant_config(quant)
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    return AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)


def _module_names(model: PreTrainedModel) -> set[str]:
    return {name for name, _ in model.named_modules()}


def attach_lora(model: PreTrainedModel, cfg: LoraConfig) -> PreTrainedModel:
    """Wrap the model in LoRA adapters after checking the target modules exist."""
    if not cfg.enabled:
        return model
    names = _module_names(model)
    missing = [
        target
        for target in cfg.target_modules
        if target not in names and not any(name.endswith(f".{target}") for name in names)
    ]
    if missing:
        raise ValueError("LoRA target_modules not found in the model: " + ", ".join(missing))
    peft_config = PeftLoraConfig(
        task_type="CAUSAL_LM",
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(cfg.target_modules),
        bias=cfg.bias,
    )
    return get_peft_model(model, peft_config)


def count_parameters(model: PreTrainedModel) -> dict[str, int | float]:
    """Count total and trainable parameters and their share."""
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    pct = round(100.0 * trainable / total, 4) if total else 0.0
    return {"total": total, "trainable": trainable, "trainable_pct": pct}


def build_prompt(tokenizer: PreTrainedTokenizerBase, instruction: str, context: Any = "") -> str:
    """Build the user-only chat prompt used for generation."""
    messages = [{"role": "user", "content": build_user_content(instruction, context)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int,
    device: torch.device | None = None,
) -> str:
    """Greedily generate an answer for one prompt."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    model.eval()
    device = device or next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    generate_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if "attention_mask" in inputs:
        generate_kwargs["attention_mask"] = inputs["attention_mask"].to(device)
    if tokenizer.pad_token_id is not None:
        generate_kwargs["pad_token_id"] = tokenizer.pad_token_id
    with torch.no_grad():
        output = model.generate(input_ids, **generate_kwargs)
    return tokenizer.decode(output[0, input_ids.shape[-1] :], skip_special_tokens=True).strip()


def save_adapter(model: PreTrainedModel, path: str | Path) -> None:
    """Save only the LoRA adapter weights."""
    if not isinstance(model, PeftModel):
        raise TypeError("save_adapter expects a PeftModel from attach_lora")
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))


def load_adapter(base_model: PreTrainedModel, path: str | Path) -> PeftModel:
    """Reload a saved LoRA adapter on top of a base model."""
    adapter_dir = Path(path)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"no adapter_config.json found in {adapter_dir}")
    return PeftModel.from_pretrained(base_model, str(adapter_dir))
