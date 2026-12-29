"""The final report (PROTOCOL.md, section 10): primary comparisons, subset, per-label F1, API cost.

It reads stored predictions only. `test` reads the sealed test labels and the files of
the single test run; `val` runs the same code on the validation predictions, so the
report can be checked before the test split is opened.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slm_intent_lora import api, config, data, metrics, report

PRIMARY = "gemma-lora"
OTHER_SEED = "gemma-lora-other-seed"
BASELINES = ("tfidf", "gemma-zs", "opus-zs", "haiku-zs")
SYSTEMS = (*BASELINES, PRIMARY, OTHER_SEED, "gguf-q4", "gguf-q4-free")
API_MODELS = {"opus-zs": config.OPUS, "haiku-zs": config.HAIKU}
ALPHA = 0.05
LEAK_AUDIT = Path("results/leak_audit.json")
TEST_ROWS = 3080
TEST_NEAR_DUPLICATES = 726


def files(split: str) -> dict[str, Path]:
    """Where each system's predictions for a split are stored."""
    base = Path("results") / split
    paths = {name: base / f"{name}.jsonl" for name in (*BASELINES, PRIMARY, "gguf-q4")}
    paths["gguf-q4-free"] = base / "gguf" / "q4-cpu-free.jsonl"
    if split == "test":
        paths[OTHER_SEED] = base / f"{OTHER_SEED}.jsonl"
    else:
        chosen = json.loads((base / "lora_selection.json").read_text(encoding="utf-8"))
        paths[OTHER_SEED] = base / "lora" / f"seed{chosen['other_seed']}-epoch{chosen['epoch']}.jsonl"
    return paths


def load(path: Path, gold_rows: list[data.Row]) -> dict[str, dict[str, Any]]:
    """Predictions keyed by ID; exactly one row per gold query, no more and no fewer."""
    ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line]
    if sorted(ids) != sorted(r["id"] for r in gold_rows):
        raise ValueError(f"{path}: {len(ids)} rows, {len(set(ids))} unique, {len(gold_rows)} expected")
    return report.read_predictions(path)


def verdict(difference: float, ci: Sequence[float], p_holm: float) -> str:
    """The claim rule: Holm-adjusted p < 0.05 and a paired interval that excludes 0."""
    if p_holm < ALPHA and (ci[0] > 0 or ci[1] < 0):
        return "better" if difference > 0 else "worse"
    return "not resolved"


def comparisons(gold: list[str], pred: dict[str, list[metrics.Pred]]) -> dict[str, dict[str, Any]]:
    """The primary system against each baseline: paired difference, exact McNemar, Holm over all four."""
    raw: dict[str, dict[str, Any]] = {}
    for name in BASELINES:
        difference, low, high = metrics.paired_difference_ci(gold, pred[PRIMARY], pred[name])
        p = metrics.mcnemar_exact(gold, pred[PRIMARY], pred[name])
        raw[name] = {"difference": difference, "ci": [low, high], "p": p}
    adjusted = metrics.holm([raw[name]["p"] for name in BASELINES])
    return {
        name: raw[name]
        | {"p_holm": p_holm, "verdict": verdict(raw[name]["difference"], raw[name]["ci"], p_holm)}
        for name, p_holm in zip(BASELINES, adjusted, strict=True)
    }


def api_cost(traces: list[dict[str, Any]], model: str, n: int) -> dict[str, float]:
    """USD per 1,000 queries over every stored request, at batch prices and at standard prices."""
    batch = sum(t["usd"] for t in traces)
    standard = sum(api.usd(model, t["usage"], batch=False) for t in traces)
    return {"batch_usd_per_1000": 1000 * batch / n, "standard_usd_per_1000": 1000 * standard / n}


def build(split: str, gold_rows: list[data.Row], excluded: set[str]) -> dict[str, Any]:
    raw = {name: load(path, gold_rows) for name, path in files(split).items()}
    gold = [r["label"] for r in gold_rows]
    pred = {name: report.aligned(gold_rows, p) for name, p in raw.items()}
    kept = [r for r in gold_rows if r["id"] not in excluded]
    costs = {
        name: api_cost(api.read_traces(Path("results") / split / "api" / f"{model}.jsonl"), model, len(gold))
        for name, model in API_MODELS.items()
    }
    return {
        "split": split,
        "systems": {name: report.summary(gold_rows, p) for name, p in raw.items()},
        "comparisons": comparisons(gold, pred),
        "without_near_duplicates": {name: report.summary(kept, p) for name, p in raw.items()},
        "per_label_f1": metrics.per_label_f1(gold, pred[PRIMARY]),
        "agreement_gguf_q4_with_primary": sum(
            a == b for a, b in zip(pred["gguf-q4"], pred[PRIMARY], strict=True)
        )
        / len(gold),
        "api_cost": costs,
    }


def comparison_table(rows: dict[str, dict[str, Any]]) -> str:
    lines = [
        f"| {PRIMARY} vs | Difference [95% CI] | McNemar p | Holm p | Verdict |",
        "|---|---|---:|---:|---|",
    ]
    for name, r in rows.items():
        cells = [
            name,
            report.fmt(r["difference"], r["ci"]),
            f"{r['p']:.2e}",
            f"{r['p_holm']:.2e}",
            r["verdict"],
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def markdown(result: dict[str, Any]) -> str:
    n_kept = next(iter(result["without_near_duplicates"].values()))["n"]
    return "\n\n".join(
        [
            f"# Final report ({result['split']})",
            report.table(result["systems"]),
            "## Primary comparisons\n\n" + comparison_table(result["comparisons"]),
            f"## Without train near duplicates (n = {n_kept})\n\n"
            + report.table(result["without_near_duplicates"]),
        ]
    )


def gold_and_excluded(split: str) -> tuple[list[data.Row], set[str]]:
    if split == "val":
        return data.read_jsonl(data.PROCESSED_DIR / "val.jsonl"), set()
    gold_rows = data.load_test()
    excluded = set(json.loads(LEAK_AUDIT.read_text(encoding="utf-8"))["test_ids_with_train_near_duplicate"])
    if len(gold_rows) != TEST_ROWS or len(excluded) != TEST_NEAR_DUPLICATES:
        raise ValueError(f"expected {TEST_ROWS} test rows and {TEST_NEAR_DUPLICATES} near duplicates")
    return gold_rows, excluded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("--out", type=Path, help="directory for report.json and report.md")
    args = parser.parse_args()
    result = build(args.split, *gold_and_excluded(args.split))
    out = args.out or Path("results") / args.split
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(markdown(result) + "\n", encoding="utf-8")
    sys.stdout.write(markdown(result) + "\n")


if __name__ == "__main__":
    main()
