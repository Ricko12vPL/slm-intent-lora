"""Prompt texts and their rendering with the Gemma chat template.

The zero-shot system prompt is shared by the Gemma zero-shot run and both API
models. The fine-tune prompt has no label list. Training text and scoring
prompt come from the same function, so they cannot drift apart
(PROTOCOL.md, section 5).
"""

from typing import Any, Protocol

from slm_intent_lora.labels import LABELS

END_OF_TURN = "<turn|>"

ZERO_SHOT_SYSTEM = (
    "You route customer messages for a digital bank. Read the customer's message and choose the "
    "one intent label from the list below that best matches it. Reply with the label only, "
    "written exactly as in the list, with no other text.\n\nLabels:\n" + "\n".join(LABELS)
)

FINE_TUNE_USER = "Classify the intent of this bank customer message.\n\nMessage: {text}"

Message = dict[str, str]


class ChatTemplate(Protocol):
    def apply_chat_template(self, conversation: list[Message], **kwargs: Any) -> Any: ...


def zero_shot_messages(text: str) -> list[Message]:
    return [{"role": "system", "content": ZERO_SHOT_SYSTEM}, {"role": "user", "content": text}]


def fine_tune_messages(text: str) -> list[Message]:
    return [{"role": "user", "content": FINE_TUNE_USER.format(text=text)}]


def render(tokenizer: ChatTemplate, messages: list[Message]) -> str:
    """The prompt string up to and including the model's turn header."""
    prompt: str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def completion(label: str) -> str:
    """What the model is trained to produce and is scored on."""
    return label + END_OF_TURN


def training_text(tokenizer: ChatTemplate, text: str, label: str) -> tuple[str, str]:
    """(prompt, completion) for one fine-tuning example; the loss covers the completion only."""
    return render(tokenizer, fine_tune_messages(text)), completion(label)
