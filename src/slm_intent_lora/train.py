"""LoRA fine-tune of Gemma 4 E2B-it on Apple MPS (PROTOCOL.md, section 8; deviation of 2026-12-29).

The settings are the Colab notebook's, with three changes recorded in PROTOCOL.md, section 12:
a bfloat16 base instead of 4-bit NF4, PyTorch AdamW instead of 8-bit AdamW, and Apple MPS
instead of a T4. The model is loaded with the same class as for scoring (`gemma.load`), so the
saved adapters load there and in `gguf.merge` unchanged.

Writes adapters/seed{seed}/epoch{1,2,3}/ and results/train/seed{seed}_log_history.json.
"""

import argparse
import json
import shutil
import sys
from functools import partial
from pathlib import Path
from typing import Any

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

from slm_intent_lora import config, data, train_data
from slm_intent_lora.gemma import DTYPE, device

# Attention and MLP projections of the language model only; the audio and vision towers have
# projections with the same names, so a bare name list would train them too.
TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
# 205 projections (later layers share keys and values, so they have no k_proj or v_proj),
# two LoRA matrices each: the count Unsloth reported on Colab for the same model.
TRAINABLE_TENSORS = 410
MAX_LEN = 256
EPOCHS = 3
RUNS = Path("runs")
ADAPTERS = Path("adapters")
LOGS = Path("results/train")


def load(seed: int) -> tuple[Any, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)
    model: Any = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, revision=config.BASE_REVISION, dtype=DTYPE
    )
    torch.manual_seed(seed)  # LoRA initialisation; Unsloth's random_state did this on Colab
    lora = LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=TARGETS)
    model = get_peft_model(model.to(device()), lora)
    trainable = {n: p.dtype for n, p in model.named_parameters() if p.requires_grad}
    assert len(trainable) == TRAINABLE_TENSORS, len(trainable)
    assert all("language_model" in n for n in trainable), "only the language model may be trained"
    assert set(trainable.values()) == {torch.float32}, set(trainable.values())  # adapters stay float32
    return model, tokenizer


class EmptyCache(TrainerCallback):
    """Return MPS cached memory after every step.

    Batches are padded to their own longest example, so tensor shapes change from step to step and
    the MPS allocator keeps a buffer for each: measured on the M5 Max, driver memory grew from 24 to
    39 GB in 10 steps and the machine swapped. Emptying the cache holds it near 10 GB. It frees
    memory only and does not change any computed value.
    """

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        torch.mps.empty_cache()


def arguments(seed: int, run_dir: Path, max_steps: int) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        num_train_epochs=EPOCHS,
        max_steps=max_steps,  # -1 = all epochs; a positive value is a smoke test
        learning_rate=2e-4,
        lr_scheduler_type="linear",
        warmup_steps=0.03,  # below 1 it is a share of all steps (transformers 5 dropped warmup_ratio)
        weight_decay=0.01,
        optim="adamw_torch",  # 8-bit AdamW (bitsandbytes) needs CUDA
        fp16=False,
        bf16=False,  # no autocast: frozen bfloat16 base, float32 adapters
        logging_steps=25 if max_steps < 0 else 1,
        save_strategy="epoch" if max_steps < 0 else "no",
        save_only_model=True,
        seed=seed,
        data_seed=seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,  # not supported on MPS
    )


def train(seed: int, max_steps: int) -> Path:
    model, tokenizer = load(seed)
    fit = data.read_jsonl(data.PROCESSED_DIR / "train.jsonl")
    examples = [train_data.encode_example(tokenizer, r["text"], r["label"]) for r in fit]
    assert max(len(e["input_ids"]) for e in examples) <= MAX_LEN
    run_dir = RUNS / (f"seed{seed}" if max_steps < 0 else "smoke")
    trainer = Trainer(
        model=model,
        args=arguments(seed, run_dir, max_steps),
        train_dataset=examples,
        data_collator=partial(train_data.collate, pad_id=tokenizer.pad_token_id),
        callbacks=[EmptyCache()],
    )
    trainer.train()
    if max_steps > 0:
        trainer.save_model(str(run_dir / "adapter"))
        return run_dir / "adapter"
    return keep(seed, run_dir, trainer.state.log_history)


def keep(seed: int, run_dir: Path, log_history: list[dict[str, Any]]) -> Path:
    """Copy the three epoch adapters out of the checkpoints, and keep the training log."""
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    assert len(checkpoints) == EPOCHS, checkpoints
    for epoch, checkpoint in enumerate(checkpoints, start=1):
        target = ADAPTERS / f"seed{seed}" / f"epoch{epoch}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy(checkpoint / name, target / name)
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"seed{seed}_log_history.json"
    log.write_text(json.dumps(log_history, indent=1) + "\n", encoding="utf-8")
    return ADAPTERS / f"seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[0, 1], required=True)
    parser.add_argument("--smoke", type=int, default=-1, help="train N steps only, to runs/smoke/adapter")
    args = parser.parse_args()
    sys.stdout.write(f"{train(args.seed, args.smoke)}\n")


if __name__ == "__main__":
    main()
