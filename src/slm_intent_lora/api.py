"""Zero-shot API baselines through the Message Batches API (PROTOCOL.md, section 7).

Cost control: before each batch the ledger reserves a worst-case cost, with
every input token priced as a cache write (the most expensive input rate)
plus the full output limit. A batch that could take the total over the cap is
not sent. When the batch ends, the reservation is replaced by the billed
usage. A billed amount above its reservation means the bound failed, and the
run stops. Queries that already have a result are never sent again. Batch
creation is not retried, so an attempt is never paid twice.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from slm_intent_lora import config, data, prompts
from slm_intent_lora.labels import LABELS

# USD per million tokens, standard rates, from https://platform.claude.com/docs/en/about-claude/pricing
# (checked 2026-12-01).
# Haiku 5.5 rates apply to prompts of at most 100,000 tokens; these prompts are under 2,000.
PRICES = {
    config.OPUS: {"input": 4.0, "cache_write": 5.0, "cache_read": 0.20, "output": 20.0},
    config.HAIKU: {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
}
BATCH_DISCOUNT = 0.5  # batch rates are half the standard rates; caching multipliers stack
MAX_TOKENS = {config.OPUS: 2048, config.HAIKU: 64}
SYSTEMS = {config.OPUS: "opus-zs", config.HAIKU: "haiku-zs"}
BUDGET_USD = 20.0
FRAMING_TOKENS = 64
CHUNK = 100
PILOT = 20
POLL_SECONDS = 30
VALID = frozenset(LABELS)

Row = data.Row


class BudgetExceeded(RuntimeError):
    pass


def params(model: str, text: str) -> dict[str, Any]:
    """Request parameters fixed by the protocol."""
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": MAX_TOKENS[model],
        "system": [
            {"type": "text", "text": prompts.ZERO_SHOT_SYSTEM, "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": text}],
        "output_config": {"effort": "low"},
    }
    if model == config.HAIKU:
        body["thinking"] = {"type": "disabled"}  # Opus 5.5 cannot disable thinking
    return body


def parse(text: str) -> str | None:
    """The label, or None when the output is not exactly one of the 77 labels."""
    wrapping = " \n\t`\"'"
    cleaned = text.strip(wrapping).removesuffix(".").strip(wrapping).lower()
    return cleaned if cleaned in VALID else None


def usd(model: str, usage: dict[str, int], batch: bool = True) -> float:
    rate = PRICES[model]
    total = (
        usage.get("input_tokens", 0) * rate["input"]
        + usage.get("cache_creation_input_tokens", 0) * rate["cache_write"]
        + usage.get("cache_read_input_tokens", 0) * rate["cache_read"]
        + usage.get("output_tokens", 0) * rate["output"]
    ) / 1_000_000
    return total * (BATCH_DISCOUNT if batch else 1.0)


def worst_case_usd(model: str, rows: list[Row]) -> float:
    """Byte counts bound token counts: a byte-level BPE token always covers at least one byte."""
    system_bytes = len(prompts.ZERO_SHOT_SYSTEM.encode())
    worst = 0.0
    for row in rows:
        input_bound = system_bytes + len(row["text"].encode()) + FRAMING_TOKENS
        usage = {"cache_creation_input_tokens": input_bound, "output_tokens": MAX_TOKENS[model]}
        worst += usd(model, usage)
    return worst


class Ledger:
    """Append-only JSONL; an attempt costs its billed amount, or its reservation if never settled."""

    def __init__(self, path: Path, budget: float = BUDGET_USD) -> None:
        self.path = path
        self.budget = budget

    def _entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line]

    def committed(self) -> float:
        reserved: dict[str, float] = {}
        billed: dict[str, float] = {}
        for entry in self._entries():
            if "reserved" in entry:
                reserved[entry["attempt"]] = entry["reserved"]
            elif "billed" in entry:
                billed[entry["attempt"]] = entry["billed"]
        return sum(billed.get(attempt, amount) for attempt, amount in reserved.items())

    def reserve(self, label: str, amount: float) -> str:
        if self.committed() + amount > self.budget:
            raise BudgetExceeded(f"reserving {amount:.4f} USD would exceed the {self.budget} USD cap")
        attempt = f"{label}:{len(self._entries())}"
        self._append({"attempt": attempt, "reserved": amount})
        return attempt

    def settle(self, attempt: str, amount: float) -> None:
        self._append({"attempt": attempt, "billed": amount})

    def note_batch(self, attempt: str, batch_id: str) -> None:
        self._append({"attempt": attempt, "batch_id": batch_id})

    def pending(self) -> list[tuple[str, str, float]]:
        """(attempt, batch ID, reservation) for submitted batches that were never settled."""
        reserved: dict[str, float] = {}
        batches: dict[str, str] = {}
        settled: set[str] = set()
        for entry in self._entries():
            if "reserved" in entry:
                reserved[entry["attempt"]] = entry["reserved"]
            elif "batch_id" in entry:
                batches[entry["attempt"]] = entry["batch_id"]
            else:
                settled.add(entry["attempt"])
        return [(a, b, reserved[a]) for a, b in batches.items() if a not in settled]

    def _append(self, entry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")


def trace_row(model: str, custom_id: str, result: Any) -> dict[str, Any]:
    """One stored result; failed requests are kept with an empty output and no cost."""
    row: dict[str, Any] = {"id": custom_id, "result": result.type}
    if result.type != "succeeded":
        return row | {"text": "", "stop_reason": None, "usage": {}, "usd": 0.0}
    message = result.message
    texts = [block.text for block in message.content if block.type == "text"]
    usage = {
        key: getattr(message.usage, key) or 0
        for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    }
    return row | {
        "text": texts[-1] if texts else "",
        "stop_reason": message.stop_reason,
        "usage": usage,
        "served_model": message.model,
        "usd": usd(model, usage),
    }


Wait = Callable[[float], None]


def submit(client: Any, model: str, rows: list[Row]) -> str:
    requests = [{"custom_id": r["id"], "params": params(model, r["text"])} for r in rows]
    batch_id: str = client.messages.batches.create(requests=requests).id
    return batch_id


def collect(reader: Any, model: str, batch_id: str, wait: Wait) -> list[dict[str, Any]]:
    """Poll until the batch ends, then return one trace per request."""
    while reader.messages.batches.retrieve(batch_id).processing_status != "ended":
        wait(POLL_SECONDS)
    entries = reader.messages.batches.results(batch_id)
    return [trace_row(model, e.custom_id, e.result) | {"batch_id": batch_id} for e in entries]


def chunks(rows: list[Row], size: int) -> Iterable[list[Row]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def read_traces(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def record(traces: list[dict[str, Any]], out: Path, ledger: Ledger, attempt: str, reserved: float) -> None:
    billed = sum(t["usd"] for t in traces)
    ledger.settle(attempt, billed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(t) + "\n" for t in traces)
    if billed > reserved:
        raise BudgetExceeded(f"billed {billed:.6f} USD exceeds the {reserved:.6f} USD reservation")
    sys.stderr.write(f"{len(traces)} results, {billed:.4f} USD, total {ledger.committed():.4f}\n")


def generate(
    client: Any, reader: Any, model: str, rows: list[Row], out: Path, ledger: Ledger, wait: Wait = time.sleep
) -> None:
    """Finish batches left pending by an interrupted run, then send the queries without a result."""
    for attempt, batch_id, reserved in ledger.pending():
        if attempt.startswith(f"{model}:"):
            record(collect(reader, model, batch_id, wait), out, ledger, attempt, reserved)
    done = {t["id"] for t in read_traces(out) if t["result"] == "succeeded"}
    for part in chunks([r for r in rows if r["id"] not in done], CHUNK):
        reserved = worst_case_usd(model, part)
        attempt = ledger.reserve(f"{model}:{part[0]['id']}", reserved)
        batch_id = submit(client, model, part)
        ledger.note_batch(attempt, batch_id)
        record(collect(reader, model, batch_id, wait), out, ledger, attempt, reserved)


def predictions(rows: list[Row], traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One prediction per row from its last successful trace; anything else is invalid (pred None)."""
    latest = {t["id"]: t for t in traces}
    out = []
    for row in rows:
        trace = latest.get(row["id"], {"text": "", "stop_reason": None})
        label = parse(trace["text"]) if trace["stop_reason"] == "end_turn" else None
        out.append({"id": row["id"], "pred": label, "valid": label is not None})
    return out


def main() -> None:
    import anthropic

    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("model", choices=sorted(PRICES))
    parser.add_argument("--pilot", action="store_true", help=f"only the first {PILOT} validation queries")
    args = parser.parse_args()
    if args.split == "test" and args.pilot:
        parser.error("the pilot runs on validation only")
    rows = data.load_test() if args.split == "test" else data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    rows = rows[:PILOT] if args.pilot else rows
    out = Path(f"results/{args.split}/api/{args.model}.jsonl")
    client = anthropic.Anthropic(max_retries=0)  # never re-send a batch automatically
    reader = client.with_options(max_retries=5)  # polling and reading results are safe to retry
    generate(client, reader, args.model, rows, out, Ledger(Path("results/api_ledger.jsonl")))
    preds = predictions(rows, read_traces(out))
    data.write_jsonl(preds, Path(f"results/{args.split}/{SYSTEMS[args.model]}.jsonl"))


if __name__ == "__main__":
    main()
