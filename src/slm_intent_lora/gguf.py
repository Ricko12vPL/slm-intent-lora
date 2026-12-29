"""Merge, convert, quantise and serve the fine-tuned model with llama.cpp (PROTOCOL.md, section 9).

`build` merges an adapter into the bfloat16 base and writes F16 and Q4_K_M GGUF
files. `eval` starts a local llama-server and classifies a split one query at
a time, with or without the label grammar, recording each request's
wall-clock time. Prompts are sent as token IDs from the Hugging Face
tokenizer, so llama.cpp sees exactly the scored prompt.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from slm_intent_lora import config, data, prompts
from slm_intent_lora.labels import LABELS

LLAMA = Path("vendor/llama.cpp")
SERVER = LLAMA / "build/bin/llama-server"
PORT = 8091
MAX_NEW_TOKENS = 32
BACKENDS = {"cpu": ["--device", "none", "-ngl", "0"], "metal": ["-ngl", "99"]}
GRAMMAR = "root ::= " + " | ".join(f'"{label}"' for label in LABELS)
VALID = frozenset(LABELS)


def merge(adapter: Path, out_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, revision=config.BASE_REVISION, dtype=torch.bfloat16
    )
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION).save_pretrained(out_dir)


def build(adapter: Path, name: str) -> tuple[Path, Path]:
    merged, f16, q4 = (
        Path(f"models/{name}-merged"),
        Path(f"models/{name}-f16.gguf"),
        Path(f"models/{name}-q4_k_m.gguf"),
    )
    merge(adapter, merged)
    convert = [sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(merged), "--outtype", "f16"]
    env = {**os.environ, "PYTHONPATH": str(LLAMA / "gguf-py")}
    subprocess.run([*convert, "--outfile", str(f16)], check=True, env=env)
    subprocess.run([str(LLAMA / "build/bin/llama-quantize"), str(f16), str(q4), "Q4_K_M"], check=True)
    return f16, q4


@contextmanager
def server(model: Path, backend: str, log: Path) -> Iterator[str]:
    """A llama-server on localhost; stopped when the block ends."""
    args = [str(SERVER), "-m", str(model), "--port", str(PORT), "-c", "2048", *BACKENDS[backend]]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        process = subprocess.Popen(args, stdout=handle, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{PORT}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"llama-server did not start; see {log}")
        yield url
    finally:
        process.terminate()
        process.wait()


def request(url: str, ids: list[int], grammar: bool) -> tuple[str, str, float]:
    """(generated text, stop type, wall-clock ms) for one greedy completion."""
    body: dict[str, Any] = {"prompt": ids, "n_predict": MAX_NEW_TOKENS, "temperature": 0}
    if grammar:
        body["grammar"] = GRAMMAR
    start = time.perf_counter()
    reply = httpx.post(f"{url}/completion", json=body, timeout=300).raise_for_status().json()
    return reply["content"], reply.get("stop_type", ""), 1000 * (time.perf_counter() - start)


def parse(text: str) -> str | None:
    label = text.strip()
    return label if label in VALID else None


def encode(tokenizer: Any, text: str) -> list[int]:
    """Token IDs of the fine-tune prompt, exactly as the PyTorch scoring renders it."""
    prompt = prompts.render(tokenizer, prompts.fine_tune_messages(text))
    ids: list[int] = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    return ids


def evaluate(url: str, tokenizer: Any, rows: list[data.Row], grammar: bool, out: Path) -> None:
    """Classify rows one at a time after one warm-up request; resumes an interrupted file."""
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line}
    request(url, encode(tokenizer, "warm-up request"), grammar)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for row in rows:
            if row["id"] in done:
                continue
            text, stop, ms = request(url, encode(tokenizer, row["text"]), grammar)
            label = parse(text)
            result = {
                "id": row["id"],
                "pred": label,
                "valid": label is not None,
                "text": text,
                "stop": stop,
                "ms": round(ms, 1),
            }
            handle.write(json.dumps(result) + "\n")
            handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--adapter", type=Path, required=True)
    b.add_argument("--name", required=True)
    e = sub.add_parser("eval")
    e.add_argument("split", choices=["val", "test"])
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    e.add_argument("--free", action="store_true", help="no grammar")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "build":
        for path in build(args.adapter, args.name):
            sys.stdout.write(f"{path} {path.stat().st_size} bytes\n")
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)
    rows = data.load_test() if args.split == "test" else data.read_jsonl(data.PROCESSED_DIR / "val.jsonl")
    rows = rows[: args.limit] if args.limit else rows
    with server(args.model, args.backend, args.out.with_suffix(".server.log")) as url:
        evaluate(url, tokenizer, rows, not args.free, args.out)


if __name__ == "__main__":
    main()
