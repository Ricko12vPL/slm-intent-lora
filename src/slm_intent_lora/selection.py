"""Choose the fine-tuned adapter on validation only (PROTOCOL.md, section 8).

1. The epoch with the highest mean validation accuracy across the two seeds; ties go to the earlier epoch.
2. At that epoch, the seed with the higher validation accuracy is the primary model; ties go to seed 0.
3. The other seed at that epoch is reported as well, as a measure of seed variability.

Every adapter is scored on the same 1,001 queries, so comparing counts of correct answers is
the same as comparing accuracies, without floating-point ties.
"""

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from slm_intent_lora import data, report

SEEDS = (0, 1)
EPOCHS = (1, 2, 3)
VAL = Path("results/val")
RECORD = Path("results/selection_record.json")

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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record() -> dict[str, object]:
    """The selection record of PROTOCOL.md, section 11, step 8, committed before the test run."""
    chosen = json.loads((VAL / "lora_selection.json").read_text(encoding="utf-8"))
    tfidf = json.loads((VAL / "tfidf_selection.json").read_text(encoding="utf-8"))["selected"]
    adapter = Path(f"adapters/seed{chosen['primary_seed']}/epoch{chosen['epoch']}")
    other = Path(f"adapters/seed{chosen['other_seed']}/epoch{chosen['epoch']}")
    files = [
        adapter / "adapter_model.safetensors",
        adapter / "adapter_config.json",
        other / "adapter_model.safetensors",
        other / "adapter_config.json",
        Path("models/gemma-lora-f16.gguf"),
        Path("models/gemma-lora-q4_k_m.gguf"),
    ]
    result = {
        "tfidf": tfidf,
        "epoch": chosen["epoch"],
        "primary_seed": chosen["primary_seed"],
        "other_seed": chosen["other_seed"],
        "sha256": {str(f): sha256(f) for f in files},
    }
    RECORD.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def verify(path: Path = RECORD) -> dict[str, str]:
    """Before the test run: every recorded file still has its recorded SHA-256."""
    recorded: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))["sha256"]
    changed = [name for name, digest in recorded.items() if sha256(Path(name)) != digest]
    if changed:
        raise ValueError(f"files changed since the selection record: {changed}")
    return recorded


STEPS: dict[str, Callable[[], object]] = {"choose": run, "record": record, "verify": verify}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=sorted(STEPS))
    step = parser.parse_args().step
    sys.stdout.write(json.dumps(STEPS[step](), indent=2) + "\n")
