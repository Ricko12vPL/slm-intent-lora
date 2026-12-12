"""Write notebooks/train_qlora.ipynb from the cells below (PROTOCOL.md, section 8).

The notebook runs on Google Colab with a T4 GPU (Kaggle until 2026-12-12; see
PROTOCOL.md, section 12). It clones this
repository at a pinned commit, so training uses the same prompt and encoding code
as scoring on the Mac. Usage: uv run python notebooks/build_notebook.py <commit>
"""

import json
import sys
from pathlib import Path

CELLS = [
    """# QLoRA fine-tune of Gemma 4 E2B-it on BANKING77 (slm-intent-lora)

Colab: Runtime > Change runtime type > **T4 GPU**. Run all cells and keep the tab open. When a
seed finishes, its 3 adapters, training log and package versions download to your computer as
`seed0.zip` or `seed1.zip` (allow multiple downloads if the browser asks). After a disconnect,
set `SEEDS` in the first code cell to the seeds not yet downloaded and run all cells again.
The protocol is PROTOCOL.md, section 8, in the repository.""",
    """import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4
REPO = "https://github.com/Ricko12vPL/slm-intent-lora"
COMMIT = "{commit}"
!pip install -q unsloth==2026.11.6
![ -d repo ] || git clone -q {REPO} repo  # a rerun in the same session reuses the clone
!cd repo && git checkout -q {COMMIT} && git rev-parse HEAD
!pip freeze > /content/pip_freeze.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv
SEEDS = (0, 1)  # after a disconnect, keep only the seeds whose zip has not been downloaded""",
    """from unsloth import FastModel, is_bfloat16_supported  # first, so Unsloth can patch transformers
import json, shutil, torch
from functools import partial
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import Trainer, TrainingArguments
from google.colab import files
import sys
sys.path.insert(0, "repo/src")  # the repository's own modules, at the pinned commit
from slm_intent_lora import config, data, prompts, train_data

BASE = snapshot_download(config.BASE_MODEL, revision=config.BASE_REVISION)
FIT = data.read_jsonl(Path("repo/data/processed/train.jsonl"))
OUT = Path("/content")
print(len(FIT), torch.__version__, torch.cuda.get_device_name(0))""",
    """def load(seed):
    model, processor = FastModel.from_pretrained(
        model_name=BASE, max_seq_length=256, load_in_4bit=True, dtype=None, full_finetuning=False
    )
    # Gemma 4 comes with a multimodal processor whose __call__ takes images first; use its text tokenizer.
    tokenizer = processor.tokenizer
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=seed,
    )
    return model, tokenizer


model, tokenizer = load(SEEDS[0])
# The chat template must be the checkpoint's own, exactly as used for scoring on the Mac.
prompt, target = prompts.training_text(tokenizer, "my card has not arrived", "card_arrival")
user = prompts.FINE_TUNE_USER.format(text="my card has not arrived")
assert prompt == "<bos><|turn>user\\n" + user + "<turn|>\\n<|turn>model\\n", prompt
assert target == "card_arrival<turn|>"
trainable = [n for n, p in model.named_parameters() if p.requires_grad]
print(len(trainable), trainable[:4])
assert all("language_model" in n for n in trainable), "only the language model may be trained"
example = train_data.encode_example(tokenizer, FIT[0]["text"], FIT[0]["label"])
print(tokenizer.decode([t for t in example["labels"] if t != train_data.IGNORE]))""",
    """def train(seed, model, tokenizer):
    examples = [train_data.encode_example(tokenizer, r["text"], r["label"]) for r in FIT]
    assert max(len(e["input_ids"]) for e in examples) <= 256
    run_dir = OUT / "runs" / f"seed{seed}"
    args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="linear",
        warmup_ratio=0.03,
        weight_decay=0.01,
        optim="adamw_8bit",
        # A T4 has no bfloat16. Unsloth then reports that float16 does not work for Gemma 4 and
        # keeps the model in float32, so there is no float16 autocast either: float32 compute on a
        # T4, bfloat16 where the GPU has it. (torch.cuda.is_bf16_supported() can report emulation
        # as support, hence Unsloth's check.)
        fp16=False,
        bf16=is_bfloat16_supported(),
        logging_steps=25,
        save_strategy="epoch",
        save_only_model=True,
        seed=seed,
        data_seed=seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=examples,
        data_collator=partial(train_data.collate, pad_id=tokenizer.pad_token_id),
    )
    trainer.train()
    (run_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    assert len(checkpoints) == 3, checkpoints
    for epoch, checkpoint in enumerate(checkpoints, start=1):
        target = OUT / "adapters" / f"seed{seed}" / f"epoch{epoch}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy(checkpoint / name, target / name)
    seed_dir = OUT / "adapters" / f"seed{seed}"
    shutil.copy(run_dir / "log_history.json", seed_dir / "log_history.json")
    shutil.copy(OUT / "pip_freeze.txt", seed_dir / "pip_freeze.txt")
    # Download each seed as soon as it is done, so a later disconnect cannot lose it.
    files.download(shutil.make_archive(str(OUT / f"seed{seed}"), "zip", seed_dir))


for i, seed in enumerate(SEEDS):
    if i > 0:
        del model
        torch.cuda.empty_cache()
        model, tokenizer = load(seed)
    train(seed, model, tokenizer)""",
    """!ls -lh /content/seed*.zip
!ls -R /content/adapters | head -30""",
]


def cell(source: str, index: int) -> dict[str, object]:
    kind = "markdown" if index == 0 else "code"
    body: dict[str, object] = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        body |= {"execution_count": None, "outputs": []}
    return body


def main() -> None:
    commit = sys.argv[1]
    cells = [cell(c.replace("{commit}", commit) if i == 1 else c, i) for i, c in enumerate(CELLS)]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = Path("notebooks/train_qlora.ipynb")
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
