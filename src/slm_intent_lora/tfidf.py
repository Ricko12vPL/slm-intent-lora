"""TF-IDF + logistic regression baseline (PROTOCOL.md, section 4).

`val` runs the pre-registered grid on validation and writes the selection;
`test` refits the selected setting on the fit split and predicts the test split.
"""

import argparse
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from slm_intent_lora import data, metrics

FEATURES = ("word", "word+char")
CS = (1.0, 10.0, 100.0)
GRID = [(f, c) for f in FEATURES for c in CS]  # tie-break order: smaller feature set, then smaller C
SELECTION = Path("results/val/tfidf_selection.json")


def features(name: str) -> FeatureUnion:
    parts = [("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))]
    if name == "word+char":
        parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)))
    return FeatureUnion(parts)


def model(name: str, c: float) -> Pipeline:
    classifier = LogisticRegression(C=c, max_iter=2000, random_state=0)
    return Pipeline([("features", features(name)), ("classifier", classifier)])


def fit_predict(name: str, c: float, train: list[data.Row], rows: list[data.Row]) -> list[str]:
    pipeline = model(name, c).fit([r["text"] for r in train], [r["label"] for r in train])
    return [str(p) for p in pipeline.predict([r["text"] for r in rows])]


def select(scores: list[tuple[str, float, float]]) -> tuple[str, float]:
    """Highest accuracy; the first in GRID order wins a tie (max keeps the first maximum)."""
    name, c, _ = max(scores, key=lambda s: s[2])
    return name, c


def write_predictions(rows: list[data.Row], preds: list[str], path: Path) -> None:
    data.write_jsonl([{"id": r["id"], "pred": p} for r, p in zip(rows, preds, strict=True)], path)


def run_val() -> dict[str, object]:
    fit = data.read_jsonl(data.PROCESSED_DIR / "train.jsonl")
    val = data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    gold = [r["label"] for r in val]
    scores, predictions = [], {}
    for name, c in GRID:
        preds = fit_predict(name, c, fit, val)
        predictions[(name, c)] = preds
        scores.append((name, c, metrics.accuracy(gold, preds)))
    name, c = select(scores)
    write_predictions(val, predictions[(name, c)], Path("results/val/tfidf.jsonl"))
    result: dict[str, object] = {
        "grid": [{"features": n, "C": cc, "val_accuracy": a} for n, cc, a in scores],
        "selected": {"features": name, "C": c},
    }
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_test() -> None:
    chosen = json.loads(SELECTION.read_text(encoding="utf-8"))["selected"]
    fit = data.read_jsonl(data.PROCESSED_DIR / "train.jsonl")
    test = data.load_test()
    write_predictions(
        test, fit_predict(chosen["features"], chosen["C"], fit, test), Path("results/test/tfidf.jsonl")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    if parser.parse_args().split == "val":
        sys.stdout.write(json.dumps(run_val(), indent=2) + "\n")
    else:
        run_test()


if __name__ == "__main__":
    main()
