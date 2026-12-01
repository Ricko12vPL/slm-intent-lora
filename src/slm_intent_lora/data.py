"""Labels, the sealed test split and the stratified train/validation split.

Each row is {"id", "text", "label"}. The ID is the row's position in the
original parquet file ("train-00042"), so every derived file can be traced
back to the source. Labels use a canonical form: lower case, no trailing "?".
Two upstream names change ("Refund_not_showing_up", "reverted_card_payment?").
"""

import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from slm_intent_lora import fetch

PROCESSED_DIR = Path("data/processed")
VAL_FRACTION = 0.10
SPLIT_SEED = 0
UNSEAL_ENV = "SLM_UNSEAL_TEST"

Row = dict[str, str]


def canonical(name: str) -> str:
    return name.lower().rstrip("?")


def label_names(path: Path) -> list[str]:
    """Label names in class-index order, read from the parquet schema."""
    metadata = pq.read_schema(path).metadata[b"huggingface"]
    names: list[str] = json.loads(metadata)["info"]["features"]["label"]["names"]
    return [canonical(n) for n in names]


def read_parquet(path: Path, prefix: str) -> list[Row]:
    names = label_names(path)
    table = pq.read_table(path).to_pydict()
    return [
        {"id": f"{prefix}-{i:05d}", "text": text, "label": names[label]}
        for i, (text, label) in enumerate(zip(table["text"], table["label"], strict=True))
    ]


def load_train(raw_dir: Path = fetch.RAW_DIR) -> list[Row]:
    return read_parquet(raw_dir / "train.parquet", "train")


def load_test(raw_dir: Path = fetch.RAW_DIR) -> list[Row]:
    """The sealed test split. Refuses unless SLM_UNSEAL_TEST=1 and the file hash matches."""
    if os.environ.get(UNSEAL_ENV) != "1":
        raise PermissionError(f"the test split is sealed; set {UNSEAL_ENV}=1 for the single final run")
    path = raw_dir / "test.parquet"
    if fetch.sha256(path) != fetch.SHA256["test.parquet"]:
        raise ValueError("test.parquet does not match the pinned SHA-256")
    return read_parquet(path, "test")


def split(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """Stratified 90/10 split of the original train file, seed 0. Order follows the source IDs."""
    labels = [r["label"] for r in rows]
    fit, val = train_test_split(rows, test_size=VAL_FRACTION, stratify=labels, random_state=SPLIT_SEED)
    return sorted(fit, key=lambda r: r["id"]), sorted(val, key=lambda r: r["id"])


def write_jsonl(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    fit, val = split(load_train())
    write_jsonl(fit, PROCESSED_DIR / "train.jsonl")
    write_jsonl(val, PROCESSED_DIR / "val.jsonl")
    sys.stdout.write(f"train {len(fit)} val {len(val)}\n")


if __name__ == "__main__":
    main()
