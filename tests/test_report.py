import pytest

from slm_intent_lora import report
from slm_intent_lora.labels import LABELS

A, B = LABELS[0], LABELS[1]


def gold(n):
    return [{"id": f"v{i}", "text": "", "label": A if i % 2 else B} for i in range(n)]


def test_summary_counts_invalid_and_margin():
    rows = gold(4)
    preds = {
        "v0": {"pred": B, "scores": [0.0, 5.0]},
        "v1": {"pred": A, "scores": [-1.0, -2.0]},
        "v2": {"pred": None},
        "v3": {"pred": A},
    }
    s = report.summary(rows, preds)
    assert s["accuracy"] == 0.75
    assert s["invalid_rate"] == 0.25
    assert s["low_margin_share"] == 0.5


def test_missing_prediction_is_an_error():
    with pytest.raises(ValueError, match="no prediction"):
        report.summary(gold(2), {"v0": {"pred": B}})


def test_table_has_one_row_per_system():
    s = report.summary(gold(2), {"v0": {"pred": B}, "v1": {"pred": A}})
    assert report.table({"x": s, "y": s}).count("\n") == 3
