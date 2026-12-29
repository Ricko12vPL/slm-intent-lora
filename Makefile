.PHONY: setup data test lint leak tfidf-val api-pilot api-val gemma-zs-val train lora-val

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
