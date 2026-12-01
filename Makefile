.PHONY: setup data test lint leak tfidf-val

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
