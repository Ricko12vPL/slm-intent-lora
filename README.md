# slm-intent-lora

On the 3,080-query BANKING77 test set, a LoRA fine-tune of Gemma 4 E2B reached 0.935 accuracy (95% CI 0.926-0.944), ahead of a TF-IDF baseline (0.914, paired difference +0.022 [0.013, 0.031]), Claude Opus 5.5 zero-shot (0.886) and Claude Haiku 5.5 zero-shot (0.765), all four comparisons resolved after Holm correction; quantised to a 3.4 GB Q4_K_M GGUF it kept 0.932 and answered in a median 207 ms on the CPU of an Apple M5 Max (latency measured on validation).

A LoRA fine-tune of Google's Gemma 4 E2B (5.1B parameters, instruction-tuned) for 77-way intent classification on BANKING77, compared with a TF-IDF baseline, the same model without fine-tuning, and two Claude models used zero-shot, then quantised to a 3.4 GB GGUF file and served locally behind `POST /classify`. The evaluation protocol was frozen before any result was computed ([PROTOCOL.md](PROTOCOL.md)); the test split (3,080 queries) was run once, for all systems together.

## Results

Output of `make final-report` (`results/test/report.md`), copied verbatim. Test split, 3,080 queries; 95% percentile bootstrap intervals over queries. "Invalid" is the share of outputs that were not exactly one of the 77 labels (counted as wrong). "Margin < 1.5" is the share of queries whose two best label scores differ by less than 1.5 nats, where bfloat16 rounding alone could change the prediction.

```text
| System | n | Accuracy [95% CI] | Macro-F1 [95% CI] | Invalid | Margin < 1.5 |
|---|---:|---|---|---:|---:|
| tfidf | 3080 | 0.914 [0.903, 0.923] | 0.914 [0.903, 0.922] | 0.000 |  |
| gemma-zs | 3080 | 0.669 [0.653, 0.686] | 0.654 [0.637, 0.667] | 0.000 | 0.041 |
| opus-zs | 3080 | 0.886 [0.875, 0.897] | 0.883 [0.871, 0.893] | 0.000 |  |
| haiku-zs | 3080 | 0.765 [0.750, 0.780] | 0.762 [0.747, 0.774] | 0.007 |  |
| gemma-lora | 3080 | 0.935 [0.926, 0.944] | 0.935 [0.926, 0.943] | 0.000 | 0.062 |
| gguf-q4 | 3080 | 0.932 [0.923, 0.941] | 0.932 [0.923, 0.940] | 0.000 |  |
| gguf-q4-free | 3080 | 0.931 [0.922, 0.940] | 0.933 [0.923, 0.941] | 0.003 |  |
| gemma-lora-other-seed | 3080 | 0.932 [0.923, 0.941] | 0.932 [0.922, 0.940] | 0.000 | 0.060 |

## Primary comparisons

| gemma-lora vs | Difference [95% CI] | McNemar p | Holm p | Verdict |
|---|---|---:|---:|---|
| tfidf | 0.022 [0.013, 0.031] | 5.73e-06 | 5.73e-06 | better |
| gemma-zs | 0.266 [0.249, 0.283] | 1.22e-194 | 4.88e-194 | better |
| opus-zs | 0.049 [0.038, 0.060] | 9.53e-19 | 1.91e-18 | better |
| haiku-zs | 0.170 [0.155, 0.185] | 8.69e-113 | 2.61e-112 | better |

## Without train near duplicates (n = 2354)

| System | n | Accuracy [95% CI] | Macro-F1 [95% CI] | Invalid | Margin < 1.5 |
|---|---:|---|---|---:|---:|
| tfidf | 2354 | 0.896 [0.884, 0.908] | 0.896 [0.882, 0.906] | 0.000 |  |
| gemma-zs | 2354 | 0.648 [0.629, 0.668] | 0.636 [0.615, 0.650] | 0.000 | 0.041 |
| opus-zs | 2354 | 0.870 [0.857, 0.884] | 0.868 [0.853, 0.879] | 0.000 |  |
| haiku-zs | 2354 | 0.746 [0.728, 0.763] | 0.744 [0.725, 0.757] | 0.008 |  |
| gemma-lora | 2354 | 0.924 [0.913, 0.935] | 0.925 [0.913, 0.934] | 0.000 | 0.062 |
| gguf-q4 | 2354 | 0.921 [0.910, 0.932] | 0.922 [0.910, 0.931] | 0.000 |  |
| gguf-q4-free | 2354 | 0.920 [0.909, 0.931] | 0.923 [0.911, 0.932] | 0.004 |  |
| gemma-lora-other-seed | 2354 | 0.918 [0.907, 0.929] | 0.918 [0.906, 0.928] | 0.000 | 0.060 |
```

How to read it:
- **Primary result.** `gemma-lora` is better than all four baselines under the pre-registered rule (Holm-adjusted exact McNemar p < 0.05 and a paired 95% interval that excludes 0). The margin over TF-IDF is small: 2.2 points of accuracy, about 67 more correct answers out of 3,080.
- **Near duplicates.** 726 test queries have a near copy in the training data. Without them every system drops by 1-2 points, and the order does not change: `gemma-lora` 0.924, TF-IDF 0.896, Opus 0.870. The gap to TF-IDF grows from 2.2 to 2.8 points, so the fine-tune is not winning on memorised near copies.
- **Seeds.** The second seed (0.932) is within 0.3 points of the selected one, so the result is not a lucky seed.
- **Validation to test.** On validation `gemma-lora` scored 0.949, on test 0.935. The validation number was used to choose 1 of 6 adapters, so it is biased upwards; only the test number is a claim.
- **Hardest labels.** Per-label F1 of `gemma-lora` is lowest for `balance_not_updated_after_bank_transfer` (0.80), `card_payment_not_recognised` (0.82), `topping_up_by_card` (0.83) and `transfer_timing` (0.83): pairs of intents that differ by one detail such as pending against not received. 9 of the 77 labels have F1 1.0 (`results/test/report.json`).

### Quantisation and serving

| | F16 GGUF | Q4_K_M GGUF | LoRA adapter |
|---|---:|---:|---:|
| File size | 9.27 GB | 3.42 GB | 96.7 MB |

- **Accuracy.** On test the Q4_K_M build with the label grammar reached 0.932, against 0.935 for the unquantised model scored in PyTorch, and agreed with it on 97.1% of queries. Without the grammar it still answered with a valid label 99.7% of the time (accuracy 0.931).
- **Cost of 4-bit, on validation.** Q4_K_M against F16 GGUF, both on CPU with the grammar: 0.937 against 0.949, a paired difference of -0.012 [-0.020, -0.005]. Small but not zero.
- **Latency, on validation.** One `/completion` request to a local `llama-server`, 1,001 queries sent one at a time: p50 207 ms and p95 304 ms on CPU only (`-ngl 0`), p50 85 ms and p95 128 ms on the GPU (Metal), on an Apple M5 Max MacBook Pro with 36 GB, with other work possibly running on the same machine.
- **API cost for comparison** (from the reported usage of the test run): Opus 5.5 zero-shot 0.45 USD per 1,000 queries at batch prices (0.91 USD at standard prices), Haiku 5.5 0.008 USD (0.015). The local model has no per-query fee; hardware and energy are not costed.

### Validation

| System | Accuracy [95% CI] |
|---|---|
| tfidf | 0.911 [0.893, 0.928] |
| gemma-zs | 0.655 [0.626, 0.684] |
| opus-zs | 0.865 [0.843, 0.886] |
| haiku-zs | 0.751 [0.724, 0.778] |
| gemma-lora (selected on these queries) | 0.949 [0.935, 0.962] |
| gguf-q4 | 0.937 [0.922, 0.952] |

The six adapters on validation (seed 0 / seed 1): epoch 1 0.900 / 0.913, epoch 2 0.933 / 0.928, epoch 3 0.945 / 0.949 (`results/val/lora_selection.json`).

## Reproduce

```bash
make setup         # install pinned dependencies with uv
make data          # download BANKING77 at the pinned revision, verify SHA-256, rebuild the train/validation split
make final-report  # rebuild the test tables from the committed predictions in results/test/ (no models, no API calls)
```

`make final-report` reads the sealed test labels and the committed prediction files and writes `results/test/report.json` and `report.md`. It takes about 17 minutes on an Apple M5 Max, almost all of it the 10,000-resample bootstrap of macro-F1. Everything upstream of the predictions is in the Makefile:

- `make train` (two seeds, about 40 minutes each on Apple MPS), `make lora-val`, `make select`;
- `make gguf`, `make gguf-val`, `make gguf-report`, `make record`;
- `make final-run`, the one-time test run (paid: it calls the Anthropic API with `ANTHROPIC_API_KEY` from a gitignored `.env`);
- `make serve`, the local `/classify` endpoint (below).

The GGUF steps need llama.cpp release `b12445` built into `vendor/` ([NOTES.md](NOTES.md)).

## Method

- **Data.** BANKING77 (`PolyAI/banking77`, CC BY 4.0), pinned to one Hugging Face revision and verified by SHA-256. The 10,003 upstream training queries are split 90/10, stratified, seed 0, into 9,002 fit and 1,001 validation queries. The upstream test file is the test set, unchanged, so the numbers stay comparable with the literature. The loader refuses to read it without an explicit unseal flag.
- **Leak audit before any result.** Character n-gram TF-IDF cosine between every test and every train query: 726 of the 3,080 test queries have a train near duplicate (cosine at least 0.90), and 25 have an exact copy. Nothing was removed; the results include every system on the 2,354 test queries without a near duplicate.
- **Systems.**
  - `tfidf`: word 1-2-grams plus character 2-5-grams, logistic regression, `C` chosen on validation from a fixed grid.
  - `gemma-zs`: `google/gemma-4-E2B-it` at a pinned revision, zero-shot prompt with the 77 labels.
  - `opus-zs`, `haiku-zs`: `claude-opus-5-5` and `claude-haiku-5-5` with the same zero-shot prompt, through the Message Batches API; an output counts only if it is exactly one of the 77 labels.
  - `gemma-lora`: the same Gemma checkpoint with a LoRA adapter and a short prompt without the label list.
  - `gguf-q4`: `gemma-lora` merged, converted to GGUF and quantised to Q4_K_M, run in llama.cpp on CPU with a grammar that allows only the 77 labels; `gguf-q4-free` is the same file without the grammar.
- **Prediction for Gemma in PyTorch.** No generation: each of the 77 labels is scored by the summed log-probability of its tokens followed by the end-of-turn token, and the highest score wins. The prompt is run once and its key/value cache reused for all 77 labels. Unit tests check this against a brute-force sum on a tiny random model.
- **Fine-tuning.** LoRA r=16, alpha=16, dropout 0 on the attention and MLP projections of the language model only (205 modules, 96.7 MB adapter), learning rate 2e-4 with linear decay and 3% warmup, weight decay 0.01, batch 16, 3 epochs, loss on the label tokens only. Base in bfloat16, adapter in float32, PyTorch AdamW, on Apple MPS (M5 Max, 36 GB), about 40 minutes per seed. Two seeds; an adapter is saved after every epoch, giving 6. The epoch with the best mean validation accuracy over the two seeds, then the better seed at that epoch, was selected by a rule fixed in advance: epoch 3, seed 1. Seed 0 at epoch 3 is reported as `gemma-lora-other-seed` and is not used for claims.
- **Statistics.** Accuracy (primary) and macro-F1 over all 77 labels, with percentile bootstrap 95% intervals over queries (10,000 resamples, seed 0). `gemma-lora` is compared with each of the four baselines by an exact McNemar test with Holm correction over the four, and a paired bootstrap interval of the accuracy difference. A system is called better or worse only if the Holm-adjusted p is below 0.05 and the paired interval excludes 0.
- **Cost control.** Every API batch reserves its worst-case cost in an append-only ledger against a 20 USD cap before it is sent. All paid calls in the project (pilots, validation and test) cost 1.89 USD; the test run was 1.42 USD of it. Every test request succeeded.

## Serving

`make serve` starts llama-server with the Q4_K_M file on CPU and a FastAPI app on `127.0.0.1:8000`:

```bash
curl -s -X POST http://127.0.0.1:8000/classify \
  -H 'content-type: application/json' \
  -d '{"text": "I ordered a new card last week and it still has not come"}'
# {"label":"card_arrival","ms":178.3}
```

The app sends the same prompt token IDs as the evaluation, with the label grammar, so it serves exactly the `gguf-q4` system. Input is 1 to 1,000 characters after trimming; anything else gets HTTP 422. It listens on localhost only and has no authentication or rate limiting: it is a demonstration, not a deployment.

## When not to fine-tune

This project is one case where fine-tuning paid off, but the numbers also show when it would not:

- **If 91% is enough, use TF-IDF.** The baseline is 2.2 points behind, trains on a CPU, and needs no GPU, no adapter and no llama.cpp. The fine-tune costs two 40-minute training runs, a 3.4 GB model and about 200 ms per query on CPU.
- **If there is little labelled data, start zero-shot.** This fine-tune used 9,002 labelled queries. Without them the same model scored 0.669, and a frontier API model 0.886 with no training at all.
- **If the label set changes often.** Each new or renamed intent means new training data, retraining and re-quantising; a zero-shot prompt changes in one line.
- **If one point matters, measure the quantised build.** Going from F16 to Q4_K_M cost 1.2 points on validation; the deployed number is the GGUF one, not the PyTorch one.

## Limitations

- **One dataset, one domain.** BANKING77 is English, short, single-intent queries from one banking app; nothing here says how the model does on other domains, other languages or multi-intent messages.
- **LoRA, not QLoRA.** The plan was QLoRA on a 4-bit base on a cloud T4. No usable cloud GPU was available, so the model was trained with plain LoRA on a bfloat16 base on Apple MPS, the 16-bit fallback written in the protocol before any result (deviation log in [PROTOCOL.md](PROTOCOL.md), 2026-12-29). Hyperparameters were plan defaults and were not tuned.
- **Near duplicates in the official test set.** 726 of 3,080 test queries have a near copy in the training data. They were kept so the numbers stay comparable with the literature, and the results show the subset without them.
- **Zero-shot API baselines only.** Opus and Haiku got the label list and no examples; a few-shot prompt or a fine-tuned API model could close part of the gap. Opus 5.5 cannot run with thinking disabled, so it ran at low effort. Each API answer is one sample.
- **Different prediction rules.** The PyTorch Gemma systems score all 77 labels; the API models and GGUF builds generate text. This is part of what is being compared, not a controlled variable.
- **Hardware.** Every Gemma accuracy was computed in bfloat16 on Apple MPS, and every GGUF accuracy on the llama.cpp CPU backend; the same GGUF file gave different labels on Metal in a smoke test. Latency is from one laptop with other work running, measured on validation; treat it as rough.
- **Two seeds** give a rough idea of seed variability, not an interval.

## Use of AI in this project

Claude Code (Anthropic) wrote the code in this repository: data pinning and split, leak audit, TF-IDF grid, the label scoring, the API client with the cost ledger, the LoRA training script, selection, GGUF build and evaluation, the statistics and the final report, the `/classify` app and the tests. It also wrote the first draft of [PROTOCOL.md](PROTOCOL.md) and of this README, and ran the commands.

The author chose the base model, the API baselines and the platform changes, approved and froze the protocol, and asked for the single test run; these decisions are dated in [NOTES.md](NOTES.md). The test split was opened twice, as the protocol states: by the leak audit (counts and IDs only) and by the single final run. Claude Code looked at test accuracies while writing this README, after every prediction had been made; nothing was changed afterwards.

## License

Code: MIT. Data: BANKING77, Casanueva et al. (2020), CC BY 4.0; derived files and changes are described in [data/NOTICE.md](data/NOTICE.md). The base model, Gemma 4 E2B, is released by Google under Apache 2.0; the adapter is derived from it.
