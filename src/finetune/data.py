"""Load, explore, clean, format and split instruction data."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from datasets import Dataset, DatasetDict, load_dataset

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

TEXT_COLUMNS = ("instruction", "context", "response", "category")
REQUIRED_COLUMNS = ("instruction", "response")


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _load_jsonl(path: Path) -> Dataset:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} is not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno} must be a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no rows")
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    return Dataset.from_dict({key: [row.get(key) for row in rows] for key in keys})


def _normalize(ds: Dataset) -> Dataset:
    missing = [column for column in REQUIRED_COLUMNS if column not in ds.column_names]
    if missing:
        raise ValueError(f"dataset is missing required column(s): {', '.join(missing)}")
    for column in ("context", "category"):
        if column not in ds.column_names:
            ds = ds.add_column(column, [""] * len(ds))
    ds = ds.select_columns(list(TEXT_COLUMNS))
    return ds.map(lambda row: {column: _text(row[column]) for column in TEXT_COLUMNS})


def load_raw(cfg: Any) -> Dataset:
    """Load the Dolly split or a local JSONL and normalize its columns."""
    if cfg.local_jsonl is not None:
        path = Path(cfg.local_jsonl)
        if not path.is_file():
            raise FileNotFoundError(f"custom data file not found: {path}")
        return _normalize(_load_jsonl(path))
    ds = load_dataset(cfg.dataset_name, split="train")
    if len(ds) == 0:
        raise ValueError(f"{cfg.dataset_name} contains no rows")
    return _normalize(ds)


def explore(ds: Dataset, tokenizer: PreTrainedTokenizerBase | None = None, max_length: int | None = None) -> dict[str, Any]:
    """Summarize category counts, empty values, duplicates and text/token lengths."""
    df = ds.to_pandas()
    report: dict[str, Any] = {
        "rows": int(len(df)),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "categories": {str(key): int(value) for key, value in df["category"].value_counts().items()},
        "empty": {
            column: int((df[column].fillna("").astype(str).str.strip() == "").sum())
            for column in ("instruction", "context", "response")
        },
        "exact_duplicates": int(df.duplicated().sum()),
        "char_length": {
            column: _length_stats(df[column].fillna("").astype(str).str.len().tolist())
            for column in ("instruction", "context", "response")
        },
    }
    if tokenizer is not None and len(ds) > 0:
        texts = [tokenizer.apply_chat_template(to_messages(row), tokenize=False) for row in ds]
        lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
        report["token_length"] = _length_stats(lengths)
        if max_length is not None:
            report["token_length"]["over_max_length"] = sum(1 for length in lengths if length > max_length)
    return report


def _length_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"min": 0, "max": 0, "mean": 0.0}
    return {
        "min": int(min(values)),
        "max": int(max(values)),
        "mean": round(sum(values) / len(values), 2),
    }


def clean(ds: Dataset) -> tuple[Dataset, dict[str, int]]:
    """Drop rows with an empty instruction or response, then exact duplicates."""
    rows_before = len(ds)
    ds = ds.filter(
        lambda row: bool(_text(row["instruction"]).strip()) and bool(_text(row["response"]).strip())
    )
    dropped_empty = rows_before - len(ds)
    seen: set[tuple[str, ...]] = set()
    keep: list[int] = []
    for index, row in enumerate(ds):
        key = tuple(_text(row[column]) for column in TEXT_COLUMNS)
        if key not in seen:
            seen.add(key)
            keep.append(index)
    dropped_duplicates = len(ds) - len(keep)
    cleaned = ds.select(keep)
    return cleaned, {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "dropped_empty": dropped_empty,
        "dropped_duplicates": dropped_duplicates,
    }


def build_user_content(instruction: Any, context: Any) -> str:
    """Put the instruction first and the optional context under a Context: label."""
    instruction = _text(instruction).strip()
    context = _text(context).strip()
    return instruction if not context else f"{instruction}\n\nContext:\n{context}"


def to_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Turn one Dolly row into a user/assistant chat, putting context inside the user turn."""
    return [
        {"role": "user", "content": build_user_content(row.get("instruction"), row.get("context"))},
        {"role": "assistant", "content": _text(row.get("response")).strip()},
    ]


def format_and_filter(
    ds: Dataset, tokenizer: PreTrainedTokenizerBase, max_length: int
) -> tuple[Dataset, dict[str, Any]]:
    """Apply the chat template and drop examples longer than max_length tokens."""
    if max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("tokenizer has no chat_template; pass an instruction-tuned tokenizer")

    messages = [to_messages(row) for row in ds]
    texts = [tokenizer.apply_chat_template(item, tokenize=False) for item in messages]
    if texts:
        lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    else:
        lengths = []
    keep = [index for index, length in enumerate(lengths) if length <= max_length]

    def add_text(row: dict[str, Any]) -> dict[str, str]:
        return {"text": tokenizer.apply_chat_template(to_messages(row), tokenize=False)}

    formatted = ds.select(keep).map(add_text)
    report = {
        "max_length": max_length,
        "token_length": _length_stats(lengths),
        "over_max_length": len(lengths) - len(keep),
        "rows_after": len(formatted),
    }
    return formatted, report


def split(ds: Dataset, cfg: Any) -> DatasetDict:
    """Shuffle with a fixed seed, take num_samples and slice train/val/test."""
    if cfg.num_samples > len(ds):
        raise ValueError(
            f"need {cfg.num_samples} examples but only {len(ds)} are available after cleaning and filtering"
        )
    subset = ds.shuffle(seed=cfg.seed).select(range(cfg.num_samples))
    train_end = cfg.train_size
    val_end = train_end + cfg.val_size
    return DatasetDict(
        {
            "train": subset.select(range(0, train_end)),
            "val": subset.select(range(train_end, val_end)),
            "test": subset.select(range(val_end, cfg.num_samples)),
        }
    )


def build_datasets(cfg: Any, tokenizer: PreTrainedTokenizerBase) -> tuple[DatasetDict, dict[str, Any]]:
    """Run the full data pipeline and return the splits plus a JSON-ready report."""
    raw = load_raw(cfg)
    report: dict[str, Any] = {
        "source": cfg.dataset_name or cfg.local_jsonl,
        "raw": {"rows": len(raw), "columns": list(raw.column_names)},
        "explore": explore(raw, tokenizer=tokenizer, max_length=cfg.max_length),
    }
    cleaned, clean_report = clean(raw)
    report["clean"] = clean_report
    formatted, format_report = format_and_filter(cleaned, tokenizer, cfg.max_length)
    report["format"] = format_report
    splits = split(formatted, cfg)
    report["split"] = {name: len(part) for name, part in splits.items()}
    return splits, report


def save_report(report: dict[str, Any], results_dir: str | Path) -> Path:
    """Write data_report.json into the results folder."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "data_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
