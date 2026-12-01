"""Score Gemma, with or without an adapter, on a split (PROTOCOL.md, section 6).

One prediction per query, written as it is computed, so an interrupted run
resumes where it stopped. Each row keeps all 77 scores for later analysis.
Every reported number comes from this module on Apple MPS in bfloat16.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from slm_intent_lora import config, data, prompts, score
from slm_intent_lora.labels import LABELS

PROMPTS = {"zero-shot": prompts.zero_shot_messages, "fine-tune": prompts.fine_tune_messages}
DTYPE = torch.bfloat16


def device() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError("the protocol fixes the device: Apple MPS")
    return torch.device("mps")


def load(adapter: Path | None) -> tuple[Any, Any]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)
    model: Any = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, revision=config.BASE_REVISION, dtype=DTYPE
    )
    model = model.to(device())
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))  # unmerged, as in PROTOCOL.md
    return model.eval(), tokenizer


def done_ids(out: Path) -> set[str]:
    if not out.exists():
        return set()
    return {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line}


def run(model: Any, tokenizer: Any, rows: list[data.Row], prompt: str, out: Path) -> None:
    candidates = score.label_ids(tokenizer)
    build = PROMPTS[prompt]
    skip = done_ids(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for row in rows:
            if row["id"] in skip:
                continue
            start = time.perf_counter()
            ids = score.encode(tokenizer, prompts.render(tokenizer, build(row["text"])))
            scores = score.label_log_probs_cached(model, ids, candidates, tokenizer.pad_token_id)
            result = {
                "id": row["id"],
                "pred": score.predict(scores),
                "scores": [round(float(s), 4) for s in scores],
                "ms": round(1000 * (time.perf_counter() - start), 1),
            }
            handle.write(json.dumps(result) + "\n")
            handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("--prompt", choices=sorted(PROMPTS), required=True)
    parser.add_argument("--adapter", type=Path, help="adapter directory; omit for the base model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="first N queries only (smoke tests)")
    args = parser.parse_args()
    rows = data.load_test() if args.split == "test" else data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    rows = rows[: args.limit] if args.limit else rows
    model, tokenizer = load(args.adapter)
    assert len(score.label_ids(tokenizer)) == len(LABELS)
    run(model, tokenizer, rows, args.prompt, args.out)
    sys.stdout.write(f"{len(done_ids(args.out))} predictions in {args.out}\n")


if __name__ == "__main__":
    main()
