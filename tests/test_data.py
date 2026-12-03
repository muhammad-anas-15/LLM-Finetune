"""Data loading, cleaning, formatting, splitting and reporting."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from datasets import Dataset

from finetune.config import load_config
from finetune.data import (
    build_datasets,
    clean,
    explore,
    format_and_filter,
    load_raw,
    save_report,
    split,
    to_messages,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
TEXT_COLUMNS = ("instruction", "context", "response", "category")


@pytest.fixture(scope="module")
def data_cfg():
    return load_config(CONFIG_PATH).data


def make_rows(count: int = 20) -> list[dict[str, str]]:
    categories = ["open_qa", "classification", "summarization"]
    return [
        {
            "instruction": f"Question {index}?",
            "context": f"Background {index}." if index % 3 == 0 else "",
            "response": f"Answer {index}.",
            "category": categories[index % 3],
        }
        for index in range(count)
    ]


def write_jsonl(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "custom.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_load_local_jsonl_normalizes(tmp_path: Path, data_cfg) -> None:
    path = write_jsonl(
        tmp_path,
        [
            {"instruction": "A", "context": "ctx", "response": "R1", "category": "c1"},
            {"instruction": "B", "response": "R2"},
            {"instruction": "C", "context": None, "response": "R3", "category": None},
        ],
    )
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(path))
    ds = load_raw(cfg)
    assert ds.column_names == list(TEXT_COLUMNS)
    assert len(ds) == 3
    assert ds[0]["context"] == "ctx"
    assert ds[1]["context"] == ""
    assert ds[2]["context"] == ""
    assert ds[2]["category"] == ""


def test_load_local_jsonl_ignores_extra_columns(tmp_path: Path, data_cfg) -> None:
    path = write_jsonl(tmp_path, [{"instruction": "A", "response": "R", "id": 7}])
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(path))
    assert load_raw(cfg).column_names == list(TEXT_COLUMNS)


def test_load_missing_required_column(tmp_path: Path, data_cfg) -> None:
    path = write_jsonl(tmp_path, [{"instruction": "A"}])
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(path))
    with pytest.raises(ValueError, match="response"):
        load_raw(cfg)


def test_load_missing_file(tmp_path: Path, data_cfg) -> None:
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(tmp_path / "absent.jsonl"))
    with pytest.raises(FileNotFoundError, match="not found"):
        load_raw(cfg)


def test_load_empty_jsonl(tmp_path: Path, data_cfg) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(path))
    with pytest.raises(ValueError, match="contains no rows"):
        load_raw(cfg)


def test_load_invalid_json(tmp_path: Path, data_cfg) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(path))
    with pytest.raises(ValueError, match="not valid JSON"):
        load_raw(cfg)


def test_load_non_object_row(tmp_path: Path, data_cfg) -> None:
    path = tmp_path / "array.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    cfg = replace(data_cfg, dataset_name=None, local_jsonl=str(path))
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_raw(cfg)


def test_explore_counts(tiny_tokenizer) -> None:
    row = {"instruction": "Instr A", "context": "ctx", "response": "Resp A", "category": "open_qa"}
    rows = [
        row,
        {"instruction": "Instr B", "context": "", "response": "Resp B", "category": "classification"},
        {"instruction": "Instr C", "context": "ctx2", "response": "", "category": "classification"},
        dict(row),
    ]
    report = explore(Dataset.from_list(rows), tokenizer=tiny_tokenizer, max_length=4096)
    assert report["rows"] == 4
    assert report["categories"] == {"open_qa": 2, "classification": 2}
    assert report["empty"]["context"] == 1
    assert report["empty"]["response"] == 1
    assert report["exact_duplicates"] == 1
    assert set(report["char_length"]) == {"instruction", "context", "response"}
    assert set(report["dtypes"]) == set(TEXT_COLUMNS)
    assert report["token_length"]["over_max_length"] == 0
    assert report["token_length"]["min"] > 0

    tight = explore(Dataset.from_list(rows), tokenizer=tiny_tokenizer, max_length=1)
    assert tight["token_length"]["over_max_length"] == 4


def test_explore_without_tokenizer_skips_token_lengths() -> None:
    report = explore(Dataset.from_list(make_rows(3)))
    assert "token_length" not in report


def test_to_messages_without_context() -> None:
    messages = to_messages({"instruction": "Hi", "context": "", "response": "Hello"})
    assert messages == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]


def test_to_messages_with_context() -> None:
    messages = to_messages({"instruction": "Summarize", "context": "Some text", "response": " Done "})
    assert messages[0]["content"] == "Summarize\n\nContext:\nSome text"
    assert messages[1]["content"] == "Done"


def test_clean_drops_empty_and_duplicates() -> None:
    rows = [
        {"instruction": "Good", "context": "", "response": "Answer", "category": "c"},
        {"instruction": "   ", "context": "", "response": "Answer", "category": "c"},
        {"instruction": "Good2", "context": "", "response": "", "category": "c"},
        {"instruction": "Good", "context": "", "response": "Answer", "category": "c"},
    ]
    cleaned, report = clean(Dataset.from_list(rows))
    assert len(cleaned) == 1
    assert cleaned[0]["instruction"] == "Good"
    assert report == {
        "rows_before": 4,
        "rows_after": 1,
        "dropped_empty": 2,
        "dropped_duplicates": 1,
    }


def test_clean_keeps_unique_rows() -> None:
    cleaned, report = clean(Dataset.from_list(make_rows(5)))
    assert len(cleaned) == 5
    assert report["dropped_empty"] == 0
    assert report["dropped_duplicates"] == 0


def test_format_adds_chat_text(tiny_tokenizer) -> None:
    formatted, report = format_and_filter(Dataset.from_list(make_rows(3)), tiny_tokenizer, 4096)
    assert "text" in formatted.column_names
    assert len(formatted) == 3
    text = formatted[0]["text"]
    assert formatted[0]["instruction"] in text
    assert formatted[0]["response"] in text
    assert text.index(formatted[0]["instruction"]) < text.index(formatted[0]["response"])
    assert report["rows_after"] == 3
    assert report["over_max_length"] == 0
    assert report["token_length"]["min"] > 0


def test_format_drops_over_limit(tiny_tokenizer) -> None:
    ds = Dataset.from_list(make_rows(6))
    texts = [tiny_tokenizer.apply_chat_template(to_messages(row), tokenize=False) for row in ds]
    lengths = [len(ids) for ids in tiny_tokenizer(texts, add_special_tokens=False)["input_ids"]]
    threshold = sorted(lengths)[1]
    expected = sum(1 for length in lengths if length <= threshold)

    formatted, report = format_and_filter(ds, tiny_tokenizer, threshold)
    assert len(formatted) == expected
    assert report["over_max_length"] == len(ds) - expected
    assert report["token_length"]["max"] >= threshold
    for text in formatted["text"]:
        assert len(tiny_tokenizer(text, add_special_tokens=False)["input_ids"]) <= threshold


def test_format_all_dropped(tiny_tokenizer) -> None:
    formatted, report = format_and_filter(Dataset.from_list(make_rows(3)), tiny_tokenizer, 1)
    assert len(formatted) == 0
    assert report["over_max_length"] == 3


def test_format_requires_chat_template() -> None:
    class NoTemplate:
        chat_template = None

    with pytest.raises(ValueError, match="chat_template"):
        format_and_filter(Dataset.from_list(make_rows(1)), NoTemplate(), 128)


def test_format_rejects_bad_max_length(tiny_tokenizer) -> None:
    with pytest.raises(ValueError, match="max_length"):
        format_and_filter(Dataset.from_list(make_rows(1)), tiny_tokenizer, 0)


def test_split_sizes_and_disjoint(data_cfg) -> None:
    ds = Dataset.from_list(make_rows(1000))
    splits = split(ds, data_cfg)
    assert {name: len(part) for name, part in splits.items()} == {
        "train": 800,
        "val": 100,
        "test": 100,
    }
    train = set(splits["train"]["instruction"])
    val = set(splits["val"]["instruction"])
    test = set(splits["test"]["instruction"])
    assert not train & val
    assert not train & test
    assert not val & test


def test_split_is_reproducible_with_same_seed(data_cfg) -> None:
    cfg = replace(data_cfg, num_samples=20, train_size=12, val_size=4, test_size=4)
    ds = Dataset.from_list(make_rows(40))
    first = split(ds, cfg)
    second = split(ds, cfg)
    assert first["train"]["instruction"] == second["train"]["instruction"]
    other = split(ds, replace(cfg, seed=7))
    assert first["train"]["instruction"] != other["train"]["instruction"]


def test_split_rejects_too_few_rows(data_cfg) -> None:
    with pytest.raises(ValueError, match="need 1000 examples"):
        split(Dataset.from_list(make_rows(10)), data_cfg)


def test_build_datasets_reports_each_stage(monkeypatch, tiny_tokenizer, data_cfg) -> None:
    cfg = replace(data_cfg, num_samples=10, train_size=6, val_size=2, test_size=2, max_length=4096)
    monkeypatch.setattr("finetune.data.load_raw", lambda _cfg: Dataset.from_list(make_rows(20)))

    splits, report = build_datasets(cfg, tiny_tokenizer)
    assert {name: len(part) for name, part in splits.items()} == {"train": 6, "val": 2, "test": 2}
    assert report["raw"] == {"rows": 20, "columns": list(TEXT_COLUMNS)}
    assert report["explore"]["rows"] == 20
    assert report["clean"]["rows_after"] == 20
    assert report["format"]["rows_after"] == 20
    assert report["split"] == {"train": 6, "val": 2, "test": 2}


def test_save_report_writes_json(tmp_path: Path) -> None:
    report = {"rows": 3, "nested": {"ok": True}}
    path = save_report(report, tmp_path / "results" / "run")
    assert path == tmp_path / "results" / "run" / "data_report.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report
