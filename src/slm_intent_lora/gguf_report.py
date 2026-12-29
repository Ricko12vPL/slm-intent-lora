"""Validation numbers for the GGUF builds of the selected adapter (PROTOCOL.md, section 9).

Accuracy and invalid rates come from the CPU runs only; the Metal run is used for its
latency. Latency is the wall-clock time of one /completion request, as `gguf.evaluate` records it.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from slm_intent_lora import data, metrics, report

VAL = Path("results/val")
CPU_RUNS = {
    "q4_grammar": VAL / "gguf-q4.jsonl",
    "q4_free": VAL / "gguf" / "q4-cpu-free.jsonl",
    "f16_grammar": VAL / "gguf" / "f16-cpu-grammar.jsonl",
}
METAL_RUN = VAL / "gguf" / "q4-metal-grammar.jsonl"
FILES = {
    "f16_gguf": Path("models/gemma-lora-f16.gguf"),
    "q4_k_m_gguf": Path("models/gemma-lora-q4_k_m.gguf"),
}


def latency(predictions: dict[str, dict[str, Any]]) -> dict[str, float]:
    ms = [p["ms"] for p in predictions.values()]
    p50, p95 = np.percentile(ms, [50, 95])
    return {"p50": round(float(p50), 1), "p95": round(float(p95), 1)}


def agreement(a: list[metrics.Pred], b: list[metrics.Pred]) -> float:
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def run() -> dict[str, Any]:
    gold_rows = data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    gold = [r["label"] for r in gold_rows]
    raw = {name: report.read_predictions(path) for name, path in CPU_RUNS.items()}
    pred = {name: report.aligned(gold_rows, p) for name, p in raw.items()}
    lora = report.aligned(gold_rows, report.read_predictions(VAL / "gemma-lora.jsonl"))
    metal = report.read_predictions(METAL_RUN)
    report.aligned(gold_rows, metal)  # the Metal run must cover every query too
    diff, low, high = metrics.paired_difference_ci(gold, pred["q4_grammar"], pred["f16_grammar"])
    selection = json.loads((VAL / "lora_selection.json").read_text(encoding="utf-8"))
    adapter = Path(f"adapters/seed{selection['primary_seed']}/epoch{selection['epoch']}")
    sizes = {name: path.stat().st_size for name, path in FILES.items()}
    sizes["adapter"] = (adapter / "adapter_model.safetensors").stat().st_size
    return {
        "n": len(gold),
        "accuracy_cpu": {name: metrics.accuracy(gold, p) for name, p in pred.items()},
        "invalid_rate_cpu": {name: sum(x is None for x in p) / len(p) for name, p in pred.items()},
        "q4_minus_f16_grammar": {"difference": diff, "ci": [low, high]},
        "agreement_q4_grammar_with_gemma_lora": agreement(pred["q4_grammar"], lora),
        "latency_ms_q4_grammar": {"cpu": latency(raw["q4_grammar"]), "metal": latency(metal)},
        "machine": "Apple M5 Max, 36 GB; other work may have run at the same time",
        "bytes": sizes,
    }


if __name__ == "__main__":
    result = run()
    (VAL / "gguf_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
