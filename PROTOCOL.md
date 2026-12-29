# Evaluation protocol

**Status: FROZEN, 2026-12-01**, by the commit titled `docs: freeze protocol`, approved by the author, before the leak audit (the first step that produces a number). Any later change needs a dated entry in the deviation log (section 12).

## 1. Question

On BANKING77 (77-way intent classification), does a QLoRA fine-tune of a small open model classify customer queries more accurately than:

- a TF-IDF baseline;
- the same model without fine-tuning;
- two API models used zero-shot?

And what does the fine-tuned model cost to run locally after 4-bit quantisation, in size and latency?

## 2. Data

- **Source.** `PolyAI/banking77` on Hugging Face, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`, licence CC BY 4.0 (Casanueva et al., 2020). `src/slm_intent_lora/fetch.py` pins the SHA-256 of both files:
  - `train.parquet`: `8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a`, 10,003 rows.
  - `test.parquet`: `1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341`, 3,080 rows.
- **Labels.** The 77 names come from the parquet schema, in class-index order. They are written in canonical form: lower case, trailing `?` removed. This changes two names: `Refund_not_showing_up` and `reverted_card_payment?`. The mapping stays one-to-one. Every system predicts one of these 77 strings.
- **Splits.**
  - The upstream train file is split 90/10, stratified by label, `random_state=0` (`make data`).
  - The result is `data/processed/train.jsonl` with 9,002 rows and `data/processed/val.jsonl` with 1,001 rows; both files are committed.
  - Every system is trained only on the 9,002 rows. The validation rows are used only for selection and pilots.
- **Test seal.**
  - The upstream test file is the test set, unchanged, so the numbers stay comparable with the literature.
  - `data.load_test` refuses to read it unless `SLM_UNSEAL_TEST=1` is set and the file matches the pinned hash.
  - It is read twice in the project: once by the leak audit (section 3), and once in the single final run (section 10).

## 3. Leak audit (before any model result)

The audit reads train and test text. Its outputs are fixed here so that reading the text cannot influence any later choice.

- **Normalisation.** Unicode NFKC, lower case, every non-alphanumeric character replaced by a space, whitespace collapsed, stripped.
- **Exact duplicates.** Identical normalised text. Counted for these pairs: fit–val, train (all 10,003)–test, within train, within test.
- **Near duplicates.**
  - Cosine similarity of TF-IDF vectors over character 3–5-grams (`char_wb`), with the vectoriser fitted on train and test texts together.
  - A pair with cosine ≥ 0.90 is a near duplicate. Counts at ≥ 0.80 are reported as well.
  - For each test row, the score is its highest similarity to any train row.
- **Outputs.**
  - Counts only, plus the list of test IDs that have a train near duplicate at ≥ 0.90, in `results/leak_audit.json`.
  - No text and no test labels.
  - For fit–val pairs, which are not test, label agreement is reported as well.
- **Consequence, fixed in advance.**
  - Nothing is removed from any split.
  - The final report adds, as a secondary analysis, accuracy on the test rows without a train near duplicate (≥ 0.90).

## 4. Systems

| ID | System | Trained on | Prediction rule |
|---|---|---|---|
| `tfidf` | TF-IDF + logistic regression (scikit-learn) | fit (9,002) | argmax class probability |
| `gemma-zs` | `google/gemma-4-E2B-it` revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, no fine-tuning, zero-shot prompt (section 5) | none | label log-probability scoring (section 6) |
| `opus-zs` | `claude-opus-5-5`, zero-shot prompt | none | text output parsed (section 7) |
| `haiku-zs` | `claude-haiku-5-5`, zero-shot prompt | none | text output parsed (section 7) |
| `gemma-qlora` | the same Gemma checkpoint with a QLoRA adapter (section 8), fine-tune prompt | fit (9,002) | label log-probability scoring (section 6) |
| `gguf-q4` | `gemma-qlora` merged, converted to GGUF, quantised to Q4_K_M, run in llama.cpp | as above | greedy decoding constrained by a GBNF grammar of the 77 labels (section 9) |

`gemma-qlora` is the primary system. `gguf-q4` is the deployed form of the primary system; it is reported with the systems above but is not part of the primary comparisons.

**TF-IDF selection.**
- Grid:
  - features ∈ {word 1–2-grams, word 1–2-grams + `char_wb` 2–5-grams};
  - `C` ∈ {1, 10, 100};
  - `sublinear_tf=True`, `min_df=1`, lower case, `max_iter=2000`, `random_state=0`.
- Selection: highest validation accuracy; ties go to the smaller feature set, then the smaller `C`.

## 5. Prompts

All Gemma prompts are rendered with the model's own chat template (`apply_chat_template`, `add_generation_prompt=True`, thinking off by default). The text the model is trained or scored on is `<label><turn|>` after the generation prompt.

**Zero-shot prompt** (used by `gemma-zs`, `opus-zs`, `haiku-zs`; identical text for all three):
- System message: a fixed instruction followed by the 77 canonical labels, one per line, in class-index order.
- User message: the query text, unchanged.
- The exact text is the constant `prompts.ZERO_SHOT_SYSTEM`. It is fixed by the freeze commit and does not change after any API or Gemma result.

**Fine-tune prompt** (used by `gemma-qlora` and `gguf-q4`):
- One user message, `prompts.FINE_TUNE_USER` with the query inserted.
- No label list, because the model learns the labels in training.

**Template check.** A unit test asserts two things:
- the training text equals the scoring prompt followed by `label + "<turn|>"`;
- the token IDs of the training prompt equal the token IDs of the scoring prompt.

`gguf-q4` gets the same token IDs: the prompt is sent to llama.cpp as IDs, not as text.

## 6. Label scoring (Gemma, PyTorch)

- **Score.** For a prompt `p` and each label `y`: `score(y) = Σ log P(t_i | p, t_<i)` over the tokens of `y` followed by the end-of-turn token `<turn|>`.
  - This is the sum, not a per-token average, so it is the probability of generating exactly `y` and then stopping.
  - Including `<turn|>` resolves labels that are token prefixes of other labels.
- **Prediction.** The argmax over the 77 labels; ties go to the lower class index.
- **Device and precision.** Every reported Gemma accuracy (validation and test) is computed on the author's Apple M5 Max with PyTorch MPS in bfloat16, with the adapter applied unmerged through `peft`. The weights are checked against the Hugging Face hash: `model.safetensors` SHA-256 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`. Training runs on a CUDA GPU (section 8); its in-training numbers are not reported.
- **Computation.**
  - The prompt is run once.
  - Its key/value cache is repeated for the 77 labels, and only the label tokens are run (`score.label_log_probs_cached`).
  - This avoids recomputing the roughly 600-token zero-shot prompt 77 times.
- **Correctness tests.** The loop is the author's own PyTorch code, without `Trainer.evaluate`.
  - Unit tests check the cached and the uncached computation against a brute-force sum on a tiny random model.
  - Before the freeze, on the real model in float32 on MPS, the two computations agreed to within 2e-4 nats, including a 604-token prompt longer than the 512-token sliding window.
  - In bfloat16 the two paths differ by rounding, up to about 1.5 nats on a 17-token label. Every reported Gemma number therefore uses the cached path only.
- **Why bfloat16.** Float32 did not fit: with 36 GB of shared memory, loading the model in float32 drove the machine into swap and stalled scoring.
- **bfloat16 sensitivity, measured before the freeze.** On 60 synthetic banking-style sentences (not BANKING77), the cached and uncached bfloat16 paths chose a different label:
  - 0 of 60 times with the zero-shot prompt;
  - 5 of 60 times with the fine-tune prompt on the untuned model, whose scores over labels are nearly flat.
- **Reported indicator.** For each Gemma system, the share of queries whose top-two score margin is below 1.5 nats. This marks where rounding alone could change the prediction.

## 7. API baselines

- **Requests.**
  - Anthropic Messages API through the Message Batches API.
  - System prompt: the zero-shot prompt, marked for prompt caching.
  - User message: the query.
  - SDK `anthropic==2.8.0`.
- **`claude-opus-5-5`.** Thinking cannot be disabled on this model, so it runs at `effort: low` with `max_tokens: 2048`.
- **`claude-haiku-5-5`.** Thinking disabled, `effort: low`, `max_tokens: 64`.
- **Parsing.** Take the final text block and strip whitespace, backticks, quotes and one trailing period. The prediction is valid only if the lower-cased result is exactly one of the 77 canonical labels.
- **Invalid outputs.** An invalid output counts as wrong. This includes a refusal or `stop_reason: max_tokens`.
  - In macro-F1 it is a false negative for the gold label and a false positive for no label.
  - The same rule applies to unconstrained GGUF outputs.
  - The invalid rate is reported per system.
- **Budget.**
  - Hard cap of 20 USD for the whole project, tracked by a ledger that reserves the worst-case cost before each batch.
  - Before any full run, a pilot of 20 validation queries per model measures the cost per query.
  - If the projected total for validation plus test exceeds 15 USD, stop and decide with the author before spending more.
- **Traces.** Every request and response, with the model name and usage the API reported, is stored under `results/`. The API key is never stored.

## 8. Fine-tuning

- **Base and method.**
  - The `gemma-zs` checkpoint, loaded in 4-bit NF4 (bitsandbytes) through Unsloth on a Kaggle T4 GPU.
  - LoRA on the language model's attention and MLP projections only (`q,k,v,o,gate,up,down`); vision and audio towers are frozen and unused.
- **Hyperparameters.** Plan defaults, not tuned:
  - LoRA r=16, alpha=16, dropout 0;
  - learning rate 2e-4, linear decay, warmup 3% of steps, weight decay 0.01, AdamW 8-bit;
  - effective batch size 16; maximum sequence length 256 tokens; 3 epochs.
- **Loss.** Cross-entropy on the response tokens only (`<label><turn|>`); prompt tokens are masked. A unit test on the collator output checks the mask.
- **Seeds.** 0 and 1. The seed sets LoRA initialisation and data order.
- **Checkpoints.** The adapter is saved at the end of epochs 1, 2 and 3, giving 6 adapters.
- **Selection on validation only.**
  1. Pick the epoch with the highest mean validation accuracy across the two seeds; ties go to the earlier epoch.
  2. At that epoch, the seed with the higher validation accuracy is the primary model; ties go to seed 0.
  3. The other seed is reported on test as well, as a measure of seed variability. It is not used for claims.
- **Record.** The training notebook is committed with its saved output. Package versions are pinned in its first cell.
- **If 4-bit fails.** The official Unsloth notebook for this model loads it in 16-bit, so 4-bit loading on a T4 is not yet proven.
  - If 4-bit loading or training fails, the fallback is 16-bit LoRA with the same settings.
  - It is recorded as a dated deviation, and every claim then says LoRA, not QLoRA.

## 9. Quantisation and serving

- **Conversion and quantisation.**
  - Merge the selected adapter into the bfloat16 base (`merge_and_unload`).
  - Convert the text model to GGUF F16 with llama.cpp `convert_hf_to_gguf.py`, at a pinned llama.cpp release recorded in NOTES.md.
  - Quantise to Q4_K_M with `llama-quantize`.
- **Requests.** Requests go to `llama-server` `/completion`.
  - The prompt is sent as token IDs from the Hugging Face tokenizer, so it is identical to the scored prompt.
  - The server defaults stay on, including prompt caching.
- **Decoding.**
  - Greedy decoding, temperature 0, at most 32 new tokens.
  - Constrained: a GBNF grammar whose root is the alternation of the 77 label strings.
  - Unconstrained: the same settings without the grammar. An output is invalid unless it is exactly one label after stripping whitespace.
- **Backend.** Every reported GGUF accuracy and invalid rate (F16 and Q4_K_M) is computed on the CPU backend (`--device none -ngl 0`). The same file gave different labels on CPU and Metal in a smoke test, so the backend is fixed. Metal is used only for the second latency measurement.
- **Reported for `gguf-q4`.**
  - Accuracy with the grammar.
  - Accuracy and invalid rate without the grammar.
  - File sizes of the F16 and Q4_K_M GGUF files and of the adapter.
- **Quantisation effect.**
  - Q4_K_M against F16 GGUF, both with the grammar, as a paired accuracy difference with a paired bootstrap 95% CI. This is a descriptive measure, not a hypothesis test.
  - The agreement rate between `gguf-q4` (grammar) and `gemma-qlora` (log-probability scoring) is also reported.
- **Latency.**
  - Wall-clock time of one `/completion` request to a local `llama-server`, sent sequentially over the 1,001 validation queries after one warm-up request.
  - Measured on CPU only (`--device none -ngl 0`) and on the GPU (Metal, `-ngl 99`). The thread count is llama.cpp's default, 6 on this machine.
  - Reported as p50 and p95, naming the machine (Apple M5 Max, 36 GB) and noting that other work may run on it.
- **Cost per 1,000 queries.**
  - API systems: billed USD from the reported usage at batch prices, and the same tokens at standard prices.
  - Local systems: no per-query fee. Hardware and energy are not costed.

## 10. Metrics and statistics

- **Metrics.**
  - Accuracy (primary).
  - Macro-F1 over all 77 labels (`zero_division=0`).
- **Intervals.** Percentile bootstrap 95% CI over queries, 10,000 resamples, seed 0.
- **Primary comparisons.** `gemma-qlora` against each of `tfidf`, `gemma-zs`, `opus-zs` and `haiku-zs` on test, four comparisons in all.
  - Exact McNemar test (two-sided binomial on the discordant pairs) with Holm correction over the four.
  - Paired bootstrap 95% CI of the accuracy difference.
- **Claim rule.** A system is called better or worse only if the Holm-adjusted p < 0.05 and the paired CI excludes 0. Otherwise the report says the difference was not resolved.
- **Secondary.**
  - Every system on the test rows without a train near duplicate (section 3).
  - Per-label F1 for `gemma-qlora`.
  - All validation numbers.
- **Final run.**
  - Only on the author's explicit request.
  - All systems are evaluated on test once, together, after the selection record (section 11) is committed.
  - A run that crashes may be resumed; a completed run is never repeated.
  - Results go to `results/test/` and the README.

## 11. Run order

1. Freeze this protocol.
2. Leak audit.
3. `tfidf` grid on validation.
4. API pilots (20 validation queries per model), then full validation for both API models.
5. `gemma-zs` on validation.
6. Training on Kaggle (2 seeds), then validation scoring of the 6 adapters on the Mac, then selection.
7. Merge, GGUF conversion and quantisation; validation accuracy, invalid rates and latency of the GGUF builds.
8. Commit a selection record: selected TF-IDF setting, epoch, primary seed, file hashes of the adapter and the GGUF files.
9. Single test run for all systems; report.

## 12. Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-12-12 | Training platform: Google Colab T4 instead of Kaggle T4 (sections 8 and 11). Same GPU model, same Unsloth pin, same training code at the freeze commit `d465139`; only the output path and the download step in the notebook change. | The author's Kaggle account could not pass identity verification, so GPU sessions stayed locked. No fine-tuning result existed at the time of the change. |
| 2026-12-12 | Training notebook, after the first Colab attempt: (a) the tokenizer is the text tokenizer inside the processor that Unsloth returns for Gemma 4 (the processor's own call treats text as images); (b) on a T4, training computes in float32 with no float16 autocast, because Unsloth reports that float16 does not work for Gemma 4 and loads it in float32; (c) each seed's adapters download to the author's computer as soon as that seed finishes, so a later disconnect cannot lose them (mounting Google Drive failed with a credential error). Hyperparameters, data and the 4-bit base are unchanged. | The first run stopped with a `decode_image` error before training; no adapter or result existed. |
| 2026-12-29 | Fine-tuning method and platform: **LoRA on a bfloat16 base on Apple MPS (M5 Max, 36 GB)** instead of QLoRA on a 4-bit NF4 base on a T4 (sections 1, 4 and 8). This is the 16-bit fallback of section 8. Unchanged: data, prompt, loss mask, LoRA r=16, alpha=16, dropout 0 on the same 205 language-model projections (410 trainable tensors, the count Unsloth reported on Colab), learning rate 2e-4 with linear decay and 3% warmup (51 of 1,689 steps), weight decay 0.01, batch 16, 3 epochs, seeds 0 and 1, the epoch checkpoints and the selection rule. Changed: (a) the base stays in bfloat16, as for scoring, and the LoRA weights in float32, with no autocast; (b) PyTorch AdamW instead of 8-bit AdamW (bitsandbytes needs CUDA); (c) no Unsloth: transformers 5.23.0, peft 0.21.3 and torch 2.15.0 from `uv.lock`, the model loaded with the same class as for scoring; (d) the MPS memory cache is emptied after every step, which frees memory and changes no value; (e) the record is `src/slm_intent_lora/train.py`, the training logs in `results/train/` and the lockfile, instead of a notebook with saved output, and the Colab notebook is removed. The system `gemma-qlora` is renamed `gemma-lora`, and wherever sections 1-11 say QLoRA, read LoRA. Smoke tests before the run: up to 40 steps on the fit data, and the 40-step adapter scored on the first 50 validation queries only to check that it loads in the scoring code; no adapter was selected or compared. | No usable cloud GPU: Kaggle identity verification failed, Colab needs the author's open browser tab and failed twice, and the AWS account at hand has a GPU quota of 0. The author chose local LoRA over waiting for a quota. No fine-tuning result existed. |
