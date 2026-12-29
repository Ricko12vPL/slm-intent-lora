"""POST /classify: one banking query to one of the 77 intents (PROTOCOL.md, section 9).

The served model is the Q4_K_M GGUF build of the selected adapter, run by a local
llama-server with the label grammar, exactly as in the evaluation: the fine-tune
prompt goes in as token IDs, decoding is greedy. The app listens on localhost only.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from slm_intent_lora import config, gguf

MAX_CHARS = 1000  # the longest BANKING77 training query has 433 characters
MODEL = Path("models/gemma-lora-q4_k_m.gguf")
APP_PORT = 8000

Classifier = Callable[[str], tuple[str | None, float]]  # text -> (label or None, milliseconds)


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class Intent(BaseModel):
    label: str
    ms: float


def create_app(classify: Classifier) -> FastAPI:
    app = FastAPI(title="slm-intent-lora", version="1.0.0")

    @app.post("/classify")
    def classify_query(query: Query) -> Intent:
        label, ms = classify(query.text)
        if label is None:  # cannot happen with the grammar; kept so a bad output is never returned
            raise HTTPException(status_code=502, detail="model output is not one of the 77 labels")
        return Intent(label=label, ms=round(ms, 1))

    return app


def llama_classifier(url: str, tokenizer: Any) -> Classifier:
    def classify(text: str) -> tuple[str | None, float]:
        output, _, ms = gguf.request(url, gguf.encode(tokenizer, text), grammar=True)
        return gguf.parse(output), ms

    return classify


def main() -> None:
    import uvicorn
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=sorted(gguf.BACKENDS), default="cpu")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)
    with gguf.server(args.model, args.backend, Path("results/serve.server.log")) as url:
        uvicorn.run(create_app(llama_classifier(url, tokenizer)), host="127.0.0.1", port=APP_PORT)


if __name__ == "__main__":
    main()
