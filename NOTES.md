# Notes

Decisions made by the author. Claude Code drafts code and documents; the choices below are the author's.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-01 | Train with QLoRA on a Kaggle T4 GPU, not locally | 4-bit bitsandbytes needs CUDA; the Apple M5 Max would only allow plain LoRA or MLX, which changes what the project shows. The Mac runs evaluation, GGUF conversion and serving. |
| 2026-12-01 | API baselines: Claude Opus 5.5 (frontier) and Claude Haiku 5.5 (low-cost tier) | Two points on the cost/accuracy line; projected total within the 20 USD cap. |
| 2026-12-01 | Base model `google/gemma-4-E2B-it` as planned | Apache 2.0, not gated, supported by Unsloth, transformers and llama.cpp. |
| 2026-12-01 | Freeze PROTOCOL.md after the toolchain smoke tests; approve the leak audit reading test text (counts and IDs only), the validation runs and the API pilot | Pre-registration before any number. |
| 2026-12-12 | Drop Kaggle; train on Google Colab (free T4) | Kaggle identity verification kept failing after ID and phone confirmation, so GPU sessions stayed locked. Colab gives the same T4. |
| 2026-12-29 | Train plain LoRA (bfloat16 base, no 4-bit) on the M5 Max instead of QLoRA on a cloud T4 | Colab kept failing and the only AWS account at hand has no GPU quota. This is the 16-bit fallback already written in PROTOCOL.md, section 8; every claim now says LoRA. |
| 2026-12-29 | Run the single test pass now, for all systems, after the selection record (commit `42d12c1`) | Validation work is complete; asked for the final run so the project can be finished. |

## Environment

- Machine: MacBook Pro, Apple M5 Max, 36 GB unified memory (arm64). The workspace plan said a 2018 MacBook Pro; that was wrong and was corrected on 2026-12-01.
- llama.cpp: release `b12445` (2026-11-16), source tarball SHA-256 `bfbc1c398f74b51c5a2e5d7ade6e73a5063e15267e2503b202c28c22a84124ee`, built with Metal into `vendor/` (gitignored).
