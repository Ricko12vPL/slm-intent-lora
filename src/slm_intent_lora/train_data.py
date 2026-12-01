"""Fine-tuning examples and batches (PROTOCOL.md, section 8).

The loss covers the completion only: prompt positions get the label -100,
which PyTorch's cross-entropy ignores. The training notebook imports this
module, so training and scoring tokenise the same strings in the same way.
"""

from typing import Any

import torch

from slm_intent_lora import prompts
from slm_intent_lora.score import encode

IGNORE = -100

Example = dict[str, list[int]]


def encode_example(tokenizer: Any, text: str, label: str) -> Example:
    prompt, completion = prompts.training_text(tokenizer, text, label)
    prompt_ids, completion_ids = encode(tokenizer, prompt), encode(tokenizer, completion)
    return {
        "input_ids": prompt_ids + completion_ids,
        "labels": [IGNORE] * len(prompt_ids) + completion_ids,
    }


def collate(batch: list[Example], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad to the longest example; padding is masked from attention and loss."""
    longest = max(len(e["input_ids"]) for e in batch)

    def pad(values: list[int], fill: int) -> list[int]:
        return values + [fill] * (longest - len(values))

    return {
        "input_ids": torch.tensor([pad(e["input_ids"], pad_id) for e in batch]),
        "labels": torch.tensor([pad(e["labels"], IGNORE) for e in batch]),
        "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in batch]),
    }
