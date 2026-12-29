.PHONY: setup data test lint leak tfidf-val api-pilot api-val gemma-zs-val train lora-val select gguf gguf-val gguf-report record final-run final-report serve

# Paid targets read ANTHROPIC_API_KEY from the gitignored .env (one line: ANTHROPIC_API_KEY=...)
PAID := uv run --env-file .env
# The test split is read only by the leak audit and the single final run (PROTOCOL.md, section 2).
UNSEAL := SLM_UNSEAL_TEST=1

setup:  ## install pinned dependencies
	uv sync --locked

data:  ## download BANKING77 at the pinned revision, verify hashes, rebuild the train/validation split
	uv run python -m slm_intent_lora.fetch
	uv run python -m slm_intent_lora.data

test:  ## unit tests with coverage
	uv run pytest --cov=slm_intent_lora --cov-report=term-missing

lint:  ## style, lint and type checks
	uv run ruff format --check src tests
	uv run ruff check src tests
	uv run mypy src

leak:  ## leak audit: counts and test IDs only, no text (PROTOCOL.md, section 3)
	$(UNSEAL) uv run python -m slm_intent_lora.leak

tfidf-val:  ## TF-IDF grid on validation and selection (PROTOCOL.md, section 4)
	uv run python -m slm_intent_lora.tfidf val

api-pilot:  ## PAID: 20 validation queries per API model, to measure the cost per query (PROTOCOL.md, section 7)
	$(PAID) python -m slm_intent_lora.api val claude-haiku-5-5 --pilot
	$(PAID) python -m slm_intent_lora.api val claude-opus-5-5 --pilot

api-val:  ## PAID: both API models on all 1,001 validation queries
	$(PAID) python -m slm_intent_lora.api val claude-haiku-5-5
	$(PAID) python -m slm_intent_lora.api val claude-opus-5-5

gemma-zs-val:  ## Gemma zero-shot on validation (Apple MPS, bfloat16)
	uv run python -m slm_intent_lora.gemma val --prompt zero-shot --out results/val/gemma-zs.jsonl

train:  ## LoRA fine-tune, seeds 0 and 1, 3 epochs each (Apple MPS, about 35 minutes per seed)
	caffeinate -i uv run python -m slm_intent_lora.train --seed 0
	caffeinate -i uv run python -m slm_intent_lora.train --seed 1

lora-val:  ## score the 6 epoch adapters on validation (Apple MPS, bfloat16), for selection (PROTOCOL.md, section 8)
	for s in 0 1; do for e in 1 2 3; do \
		uv run python -m slm_intent_lora.gemma val --prompt fine-tune --adapter adapters/seed$$s/epoch$$e \
			--out results/val/lora/seed$$s-epoch$$e.jsonl || exit 1; \
	done; done

select:  ## choose epoch and primary seed from the 6 validation runs (PROTOCOL.md, section 8)
	uv run python -m slm_intent_lora.selection choose

ADAPTER := adapters/seed1/epoch3
GGUF_EVAL := uv run python -m slm_intent_lora.gguf eval val

gguf:  ## merge the selected adapter (results/val/lora_selection.json), convert to F16 GGUF, quantise to Q4_K_M
	uv run python -m slm_intent_lora.gguf build --adapter $(ADAPTER) --name gemma-lora

gguf-val:  ## GGUF on validation: accuracy on CPU (grammar, free; Q4_K_M and F16), latency on CPU and Metal (section 9)
	$(GGUF_EVAL) --model models/gemma-lora-q4_k_m.gguf --backend cpu --out results/val/gguf-q4.jsonl
	$(GGUF_EVAL) --model models/gemma-lora-q4_k_m.gguf --backend cpu --free --out results/val/gguf/q4-cpu-free.jsonl
	$(GGUF_EVAL) --model models/gemma-lora-f16.gguf --backend cpu --out results/val/gguf/f16-cpu-grammar.jsonl
	$(GGUF_EVAL) --model models/gemma-lora-q4_k_m.gguf --backend metal --out results/val/gguf/q4-metal-grammar.jsonl

gguf-report:  ## GGUF validation summary: accuracy, invalid rate, Q4 vs F16, latency p50/p95, file sizes
	uv run python -m slm_intent_lora.gguf_report

record:  ## selection record with SHA-256 of the chosen adapters and GGUF files (PROTOCOL.md, section 11, step 8)
	uv run python -m slm_intent_lora.selection record

OTHER_ADAPTER := adapters/seed0/epoch3
SCORE_TEST := $(UNSEAL) caffeinate -i uv run python -m slm_intent_lora.gemma test
GGUF_TEST := $(UNSEAL) caffeinate -i uv run python -m slm_intent_lora.gguf eval test --model models/gemma-lora-q4_k_m.gguf --backend cpu

final-run:  ## PAID, ONCE: every system on the sealed test split, after `make record` (PROTOCOL.md, sections 10-11)
	uv run python -m slm_intent_lora.selection verify
	$(UNSEAL) uv run python -m slm_intent_lora.tfidf test
	$(UNSEAL) $(PAID) python -m slm_intent_lora.api test claude-haiku-5-5
	$(UNSEAL) $(PAID) python -m slm_intent_lora.api test claude-opus-5-5
	$(SCORE_TEST) --prompt zero-shot --out results/test/gemma-zs.jsonl
	$(SCORE_TEST) --prompt fine-tune --adapter $(ADAPTER) --out results/test/gemma-lora.jsonl
	$(SCORE_TEST) --prompt fine-tune --adapter $(OTHER_ADAPTER) --out results/test/gemma-lora-other-seed.jsonl
	$(GGUF_TEST) --out results/test/gguf-q4.jsonl
	$(GGUF_TEST) --free --out results/test/gguf/q4-cpu-free.jsonl

final-report:  ## test tables: primary comparisons (McNemar + Holm), near-duplicate-free subset, per-label F1, API cost
	$(UNSEAL) uv run python -m slm_intent_lora.final test

serve:  ## POST /classify on http://127.0.0.1:8000, served by the Q4_K_M GGUF build on CPU
	uv run python -m slm_intent_lora.serve
