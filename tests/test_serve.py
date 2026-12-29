import pytest
from fastapi.testclient import TestClient

from slm_intent_lora import gguf, serve
from slm_intent_lora.labels import LABELS


def client(output):
    return TestClient(serve.create_app(lambda text: (output, 12.34)))


def test_classify_returns_the_label():
    reply = client(LABELS[0]).post("/classify", json={"text": "  my card has not arrived  "})
    assert reply.status_code == 200
    assert reply.json() == {"label": LABELS[0], "ms": 12.3}


@pytest.mark.parametrize(
    "body",
    [{"text": ""}, {"text": "   "}, {"text": "x" * (serve.MAX_CHARS + 1)}, {}, {"text": "hi", "extra": 1}],
)
def test_classify_rejects_bad_input(body):
    assert client(LABELS[0]).post("/classify", json=body).status_code == 422


def test_invalid_model_output_is_an_error_not_a_label():
    reply = client(None).post("/classify", json={"text": "hello"})
    assert reply.status_code == 502


def test_llama_classifier_uses_the_grammar(monkeypatch):
    sent = {}

    def fake_request(url, ids, grammar):
        sent.update(url=url, ids=ids, grammar=grammar)
        return f" {LABELS[3]}\n", "eos", 80.0

    monkeypatch.setattr(gguf, "request", fake_request)
    monkeypatch.setattr(gguf, "encode", lambda tokenizer, text: [1, 2, 3])
    classify = serve.llama_classifier("http://127.0.0.1:1", tokenizer=None)
    assert classify("card") == (LABELS[3], 80.0)
    assert sent == {"url": "http://127.0.0.1:1", "ids": [1, 2, 3], "grammar": True}
