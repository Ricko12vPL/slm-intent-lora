import pytest

from slm_intent_lora import config, prompts
from slm_intent_lora.labels import LABELS

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)


def test_zero_shot_prompt_lists_every_label_once():
    lines = prompts.ZERO_SHOT_SYSTEM.split("Labels:\n")[1].split("\n")
    assert tuple(lines) == LABELS


def test_training_text_is_the_scoring_prompt_plus_completion(tokenizer):
    # The pitfall from the plan: a different chat template in training and inference.
    text, label = "my card has not arrived yet", "card_arrival"
    prompt, target = prompts.training_text(tokenizer, text, label)
    assert prompt == prompts.render(tokenizer, prompts.fine_tune_messages(text))
    assert target == "card_arrival<turn|>"
    full = tokenizer.apply_chat_template(
        prompts.fine_tune_messages(text) + [{"role": "assistant", "content": label}], tokenize=False
    )
    assert full == prompt + target + "\n"


def test_rendered_prompt_ends_with_the_model_turn_and_no_thinking(tokenizer):
    for messages in (prompts.fine_tune_messages("hi"), prompts.zero_shot_messages("hi")):
        prompt = prompts.render(tokenizer, messages)
        assert prompt.endswith("<|turn>model\n")
        assert "<|think|>" not in prompt and "<|channel>" not in prompt


def test_end_of_turn_is_a_single_token(tokenizer):
    ids = tokenizer(prompts.END_OF_TURN, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1
