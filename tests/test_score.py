import pytest
import torch

from slm_intent_lora import score

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return transformers.LlamaForCausalLM(config).eval()


def brute_force(model, prompt, label):
    """One unpadded forward pass per label, full logits, explicit sum."""
    ids = torch.tensor([prompt + label])
    log_probs = torch.log_softmax(model(input_ids=ids).logits[0].float(), dim=-1)
    return sum(log_probs[len(prompt) + i - 1, token].item() for i, token in enumerate(label))


def test_batched_scores_match_brute_force(model):
    prompt = [1, 7, 3, 9, 4]
    labels = [[5, 6], [5, 6, 7], [8], [11, 12, 13, 14]]  # different lengths, one a prefix of another
    batched = score.label_log_probs(model, prompt, labels, pad_id=0)
    expected = torch.tensor([brute_force(model, prompt, label) for label in labels])
    assert torch.allclose(batched, expected, atol=1e-5)


def test_cached_scores_match_brute_force(model):
    prompt = [1, 7, 3, 9, 4, 2, 8]
    labels = [[5, 6], [5, 6, 7], [8], [11, 12, 13, 14]]
    cached = score.label_log_probs_cached(model, prompt, labels, pad_id=0)
    expected = torch.tensor([brute_force(model, prompt, label) for label in labels])
    assert torch.allclose(cached, expected, atol=1e-5)


def test_padding_token_does_not_change_scores(model):
    prompt, labels = [1, 2, 3], [[4], [5, 6, 7]]
    first = score.label_log_probs(model, prompt, labels, pad_id=0)
    second = score.label_log_probs(model, prompt, labels, pad_id=49)
    assert torch.allclose(first, second, atol=1e-6)


def test_predict_breaks_ties_towards_the_lower_index():
    assert score.predict(torch.tensor([0.0, 2.0, 2.0]), ["a", "b", "c"]) == "b"
