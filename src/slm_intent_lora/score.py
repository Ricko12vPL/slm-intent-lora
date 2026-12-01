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


@torch.no_grad()
def label_log_probs_cached(
    model: Any, prompt: list[int], labels: list[list[int]], pad_id: int
) -> torch.Tensor:
    """The same sums as label_log_probs, with the prompt computed once.

    The prompt's key/value cache is copied once per label, and only the label
    tokens are run through the model. The first label token is predicted by
    the prompt's last position; token i by label position i - 1.
    """
    device = next(model.parameters()).device
    out = model(input_ids=torch.tensor([prompt], device=device), use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    cache.batch_repeat_interleave(len(labels))
    longest = max(len(ids) for ids in labels)
    padded = [ids + [pad_id] * (longest - len(ids)) for ids in labels]
    targets = torch.tensor(padded, device=device)
    following = model(input_ids=targets, past_key_values=cache, use_cache=True).logits[:, :-1]
    first = out.logits[:, -1:].expand(len(labels), 1, -1)
    log_probs = torch.log_softmax(torch.cat([first, following], dim=1).float(), dim=-1)
    token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    lengths = torch.tensor([len(ids) for ids in labels], device=device)
    in_label = torch.arange(longest, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    return (token_log_probs * in_label).sum(dim=1).cpu()


def predict(scores: torch.Tensor, labels: Sequence[str] = LABELS) -> str:
    """Highest score; torch.argmax returns the first maximum, so ties go to the lower index."""
    return labels[int(torch.argmax(scores))]
