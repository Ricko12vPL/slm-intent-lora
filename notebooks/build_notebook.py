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

Colab: Runtime > Change runtime type > **T4 GPU**. Run all cells and keep the tab open; the
outputs (6 adapters, training logs, package versions) are written to `/content/outputs.zip`,
and the last cell downloads it.
The protocol is PROTOCOL.md, section 8, in the repository.""",
    """import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4
REPO = "https://github.com/Ricko12vPL/slm-intent-lora"
COMMIT = "{commit}"
!pip install -q unsloth==2026.11.6
!git clone -q {REPO} repo && cd repo && git checkout -q {COMMIT}
!pip freeze > /content/pip_freeze.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv""",
    """from unsloth import FastModel, is_bfloat16_supported  # first, so Unsloth can patch transformers
import json, shutil, torch
from functools import partial
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import Trainer, TrainingArguments
import sys
sys.path.insert(0, "repo/src")  # the repository's own modules, at the pinned commit
from slm_intent_lora import config, data, prompts, train_data

BASE = snapshot_download(config.BASE_MODEL, revision=config.BASE_REVISION)
FIT = data.read_jsonl(Path("repo/data/processed/train.jsonl"))
OUT = Path("/content")
print(len(FIT), torch.__version__, torch.cuda.get_device_name(0))""",
    """def load(seed):
    model, tokenizer = FastModel.from_pretrained(
        model_name=BASE, max_seq_length=256, load_in_4bit=True, dtype=None, full_finetuning=False
    )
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


model, tokenizer = load(0)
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
    run_dir = OUT / f"seed{seed}"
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
        # A T4 has no native bfloat16; torch.cuda.is_bf16_supported() can report emulation as support.
        fp16=not is_bfloat16_supported(),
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
    shutil.copy(run_dir / "log_history.json", OUT / "adapters" / f"seed{seed}" / "log_history.json")


train(0, model, tokenizer)""",
    """del model
torch.cuda.empty_cache()
model, tokenizer = load(1)
train(1, model, tokenizer)""",
    """shutil.copy(OUT / "pip_freeze.txt", OUT / "adapters" / "pip_freeze.txt")
shutil.make_archive(str(OUT / "outputs"), "zip", OUT / "adapters")
!ls -R /content/adapters | head -30
!du -sh /content/outputs.zip
from google.colab import files
files.download("/content/outputs.zip")""",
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
