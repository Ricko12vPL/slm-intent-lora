import pytest

from slm_intent_lora import config, prompts, train_data
from slm_intent_lora.labels import LABELS
from slm_intent_lora.score import encode

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)


def test_loss_covers_the_completion_only(tokenizer):
    example = train_data.encode_example(tokenizer, "where is my new card?", "card_arrival")
    prompt = prompts.render(tokenizer, prompts.fine_tune_messages("where is my new card?"))
    n_prompt = len(encode(tokenizer, prompt))
    assert example["labels"][:n_prompt] == [train_data.IGNORE] * n_prompt
    assert example["labels"][n_prompt:] == example["input_ids"][n_prompt:]
    assert tokenizer.decode(example["input_ids"][n_prompt:]) == "card_arrival<turn|>"


def test_separate_tokenisation_equals_joint_tokenisation_for_every_label(tokenizer):
    # Scoring and training join token lists; llama.cpp tokenises the prompt alone and generates.
    prompt = prompts.render(tokenizer, prompts.fine_tune_messages("any message"))
    for label in LABELS:
        joint = encode(tokenizer, prompt + prompts.completion(label))
        assert joint == encode(tokenizer, prompt) + encode(tokenizer, prompts.completion(label))


def test_collate_pads_and_masks():
    batch = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}]
    out = train_data.collate(batch, pad_id=0)
    assert out["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert out["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
