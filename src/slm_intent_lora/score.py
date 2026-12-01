"""Label log-probability scoring in plain PyTorch (PROTOCOL.md, section 6).

For one prompt, the 77 candidate completions are scored in one batch. Every
row is the same prompt followed by one label's tokens, right-padded to the
longest label. The prompt occupies the same positions in every row and the
padding comes last, so under causal attention the padding never affects a
scored position. Only the last L + 1 positions get logits; position t
predicts token t + 1.
"""

from collections.abc import Sequence
from typing import Any

import torch

from slm_intent_lora import prompts
from slm_intent_lora.labels import LABELS


def encode(tokenizer: Any, text: str) -> list[int]:
    """Token IDs of text that already contains its special tokens (the rendered template)."""
    ids: list[int] = tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids


def label_ids(tokenizer: Any, labels: Sequence[str] = LABELS) -> list[list[int]]:
    """Token IDs of each completion: the label followed by the end-of-turn token."""
    return [encode(tokenizer, prompts.completion(label)) for label in labels]


@torch.no_grad()
def label_log_probs(model: Any, prompt: list[int], labels: list[list[int]], pad_id: int) -> torch.Tensor:
    """Sum of log-probabilities of each label's tokens given the prompt; shape (len(labels),)."""
    longest = max(len(ids) for ids in labels)
    padded = [ids + [pad_id] * (longest - len(ids)) for ids in labels]
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt + ids for ids in padded], device=device)
    logits = model(input_ids=input_ids, logits_to_keep=longest + 1).logits[:, :longest]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    targets = torch.tensor(padded, device=device)
    token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    lengths = torch.tensor([len(ids) for ids in labels], device=device)
    in_label = torch.arange(longest, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    return (token_log_probs * in_label).sum(dim=1).cpu()


def predict(scores: torch.Tensor, labels: Sequence[str] = LABELS) -> str:
    """Highest score; torch.argmax returns the first maximum, so ties go to the lower index."""
    return labels[int(torch.argmax(scores))]
