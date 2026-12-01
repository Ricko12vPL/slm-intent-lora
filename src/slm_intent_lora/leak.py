"""Leak audit: exact and near duplicates across splits (PROTOCOL.md, section 3).

Reads train and test text; writes counts and test IDs only, never text or test labels.
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from slm_intent_lora import data

NEAR = 0.90
LOOSE = 0.80
OUT = Path("results/leak_audit.json")

Row = data.Row


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w]|_", " ", text).split())


def exact_pairs(a: list[Row], b: list[Row]) -> list[tuple[Row, Row]]:
    """Every (row of a, row of b) pair with identical normalised text."""
    by_text: dict[str, list[Row]] = {}
    for row in b:
        by_text.setdefault(normalise(row["text"]), []).append(row)
    return [(x, y) for x in a for y in by_text.get(normalise(x["text"]), [])]


def repeated_within(rows: list[Row]) -> int:
    """Rows whose normalised text occurs more than once in the same split, counting every copy."""
    counts = Counter(normalise(r["text"]) for r in rows)
    return sum(n for n in counts.values() if n > 1)


def nearest(
    queries: list[Row], pool: list[Row], vectoriser: TfidfVectorizer
) -> tuple[np.ndarray, np.ndarray]:
    """For each query: the highest cosine similarity to any pool row, and that row's index."""
    q = vectoriser.transform([normalise(r["text"]) for r in queries])
    p = vectoriser.transform([normalise(r["text"]) for r in pool])
    sims = (q @ p.T).toarray()  # rows are L2-normalised, so the dot product is the cosine
    return sims.max(axis=1), sims.argmax(axis=1)


def audit(fit: list[Row], val: list[Row], train: list[Row], test: list[Row]) -> dict[str, object]:
    vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vectoriser.fit([normalise(r["text"]) for r in train + test])

    val_sim, val_match = nearest(val, fit, vectoriser)
    val_near = val_sim >= NEAR
    same_label = [val[i]["label"] == fit[val_match[i]]["label"] for i in np.flatnonzero(val_near)]
    fit_val_exact = exact_pairs(val, fit)

    test_sim, _ = nearest(test, train, vectoriser)
    test_ids = [test[i]["id"] for i in np.flatnonzero(test_sim >= NEAR)]
    return {
        "normalisation": "NFKC, lower case, non-alphanumerics to spaces, whitespace collapsed",
        "near_threshold": NEAR,
        "exact": {
            "fit_val_pairs": len(fit_val_exact),
            "fit_val_pairs_same_label": sum(x["label"] == y["label"] for x, y in fit_val_exact),
            "train_test_pairs": len(exact_pairs(test, train)),
            "test_rows_with_exact_train_copy": len({x["id"] for x, _ in exact_pairs(test, train)}),
            "rows_repeated_within_train": repeated_within(train),
            "rows_repeated_within_test": repeated_within(test),
        },
        "near": {
            "val_rows_with_fit_near_duplicate": int(val_near.sum()),
            "val_near_duplicates_with_same_label": int(sum(same_label)),
            "val_rows_at_loose_threshold": int((val_sim >= LOOSE).sum()),
            "test_rows_with_train_near_duplicate": len(test_ids),
            "test_rows_at_loose_threshold": int((test_sim >= LOOSE).sum()),
        },
        "test_ids_with_train_near_duplicate": test_ids,
    }


def main() -> None:
    fit = data.read_jsonl(data.PROCESSED_DIR / "train.jsonl")
    val = data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    result = audit(fit, val, data.load_train(), data.load_test())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "test_ids_with_train_near_duplicate"}
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
