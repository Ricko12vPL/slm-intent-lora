"""Tables from stored predictions (PROTOCOL.md, section 10).

`val` summarises every system that has validation predictions. Prediction
files hold one row per query: {"id", "pred"} and optionally "valid" and
"scores" (the 77 Gemma label scores).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from slm_intent_lora import data, metrics

SYSTEMS = ("tfidf", "gemma-zs", "haiku-zs", "opus-zs", "gemma-qlora", "gguf-q4")
MARGIN = 1.5  # nats; the largest bfloat16 path difference measured before the freeze


def read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["id"]: r for r in rows}


def aligned(gold_rows: list[data.Row], predictions: dict[str, dict[str, Any]]) -> list[metrics.Pred]:
    missing = [r["id"] for r in gold_rows if r["id"] not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} queries have no prediction, e.g. {missing[0]}")
    return [predictions[r["id"]]["pred"] for r in gold_rows]


def low_margin_share(predictions: dict[str, dict[str, Any]]) -> float | None:
    """Share of queries whose best and second-best label scores differ by less than MARGIN."""
    scored = [sorted(p["scores"], reverse=True) for p in predictions.values() if "scores" in p]
    if not scored:
        return None
    low: int = sum(s[0] - s[1] < MARGIN for s in scored)
    return low / len(scored)


def summary(gold_rows: list[data.Row], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    gold = [r["label"] for r in gold_rows]
    pred = aligned(gold_rows, predictions)
    return {
        "n": len(gold),
        "accuracy": metrics.accuracy(gold, pred),
        "accuracy_ci": metrics.bootstrap_ci(metrics.accuracy, gold, pred),
        "macro_f1": metrics.macro_f1(gold, pred),
        "macro_f1_ci": metrics.bootstrap_ci(metrics.macro_f1, gold, pred),
        "invalid_rate": sum(p is None for p in pred) / len(pred),
        "low_margin_share": low_margin_share(predictions),
    }


def fmt(value: float, ci: tuple[float, float]) -> str:
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def table(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| System | n | Accuracy [95% CI] | Macro-F1 [95% CI] | Invalid | Margin < 1.5 |",
        "|---|---:|---|---|---:|---:|",
    ]
    for name, r in results.items():
        margin = "" if r["low_margin_share"] is None else f"{r['low_margin_share']:.3f}"
        lines.append(
            f"| {name} | {r['n']} | {fmt(r['accuracy'], r['accuracy_ci'])} | "
            f"{fmt(r['macro_f1'], r['macro_f1_ci'])} | {r['invalid_rate']:.3f} | {margin} |"
        )
    return "\n".join(lines)


def run_val() -> str:
    gold_rows = data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    results = {}
    for name in SYSTEMS:
        path = Path(f"results/val/{name}.jsonl")
        if path.exists():
            results[name] = summary(gold_rows, read_predictions(path))
    Path("results/val/summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return table(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val"])
    parser.parse_args()
    sys.stdout.write(run_val() + "\n")


if __name__ == "__main__":
    main()
