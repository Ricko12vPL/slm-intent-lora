"""Choose the fine-tuned adapter on validation only (PROTOCOL.md, section 8).

1. The epoch with the highest mean validation accuracy across the two seeds; ties go to the earlier epoch.
2. At that epoch, the seed with the higher validation accuracy is the primary model; ties go to seed 0.
3. The other seed at that epoch is reported as well, as a measure of seed variability.

Every adapter is scored on the same 1,001 queries, so comparing counts of correct answers is
the same as comparing accuracies, without floating-point ties.
"""

import json
import shutil
import sys
from pathlib import Path

from slm_intent_lora import data, report

SEEDS = (0, 1)
EPOCHS = (1, 2, 3)
VAL = Path("results/val")

Run = tuple[int, int]  # (seed, epoch)


def choose(correct: dict[Run, int]) -> dict[str, int]:
    """correct[(seed, epoch)] is how many validation queries that adapter got right."""
    epoch = max(EPOCHS, key=lambda e: (sum(correct[(s, e)] for s in SEEDS), -e))
    primary = max(SEEDS, key=lambda s: (correct[(s, epoch)], -s))
    other = next(s for s in SEEDS if s != primary)
    return {"epoch": epoch, "primary_seed": primary, "other_seed": other}


def predictions(seed: int, epoch: int) -> Path:
    return VAL / "lora" / f"seed{seed}-epoch{epoch}.jsonl"


def run() -> dict[str, object]:
    gold_rows = data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    gold = [r["label"] for r in gold_rows]
    correct, accuracy = {}, {}
    for seed in SEEDS:
        for epoch in EPOCHS:
            pred = report.aligned(gold_rows, report.read_predictions(predictions(seed, epoch)))
            correct[(seed, epoch)] = sum(g == p for g, p in zip(gold, pred, strict=True))
            accuracy[f"seed{seed}-epoch{epoch}"] = correct[(seed, epoch)] / len(gold)
    chosen = choose(correct)
    result = {"n": len(gold), "accuracy": accuracy, **chosen}
    (VAL / "lora_selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # The primary adapter's predictions are the gemma-lora system in the validation table.
    shutil.copy(predictions(chosen["primary_seed"], chosen["epoch"]), VAL / "gemma-lora.jsonl")
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(run(), indent=2) + "\n")
