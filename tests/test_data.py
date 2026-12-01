import collections
from pathlib import Path

import pytest

from slm_intent_lora import data, fetch
from slm_intent_lora.labels import LABELS

RAW = fetch.RAW_DIR
needs_raw = pytest.mark.skipif(not (RAW / "train.parquet").exists(), reason="run make data first")


def test_canonical():
    assert data.canonical("Refund_not_showing_up") == "refund_not_showing_up"
    assert data.canonical("reverted_card_payment?") == "reverted_card_payment"
    assert data.canonical("card_arrival") == "card_arrival"


def test_labels_are_77_unique_snake_case():
    assert len(LABELS) == 77 == len(set(LABELS))
    assert all(label == data.canonical(label) and " " not in label for label in LABELS)


@needs_raw
@pytest.mark.parametrize("name", ["train.parquet", "test.parquet"])
def test_labels_match_parquet_schema(name):
    # Reads the schema only; no test rows are loaded.
    assert tuple(data.label_names(RAW / name)) == LABELS


def test_test_split_is_sealed(monkeypatch):
    monkeypatch.delenv(data.UNSEAL_ENV, raising=False)
    with pytest.raises(PermissionError):
        data.load_test()


def test_unsealed_test_split_checks_the_hash(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(data.UNSEAL_ENV, "1")
    (tmp_path / "test.parquet").write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_test(tmp_path)


def test_processed_split_sizes_and_disjointness():
    fit = data.read_jsonl(data.PROCESSED_DIR / "train.jsonl")
    val = data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    assert (len(fit), len(val)) == (9002, 1001)
    ids = [r["id"] for r in fit + val]
    assert len(set(ids)) == 10003
    assert {r["label"] for r in val} == set(LABELS)


def test_validation_is_stratified():
    fit = collections.Counter(r["label"] for r in data.read_jsonl(data.PROCESSED_DIR / "train.jsonl"))
    val = collections.Counter(r["label"] for r in data.read_jsonl(data.PROCESSED_DIR / "val.jsonl"))
    for label in LABELS:
        share = val[label] / (val[label] + fit[label])
        assert abs(share - data.VAL_FRACTION) < 0.05


@needs_raw
def test_split_reproduces_committed_files():
    fit, val = data.split(data.load_train())
    assert fit == data.read_jsonl(data.PROCESSED_DIR / "train.jsonl")
    assert val == data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
