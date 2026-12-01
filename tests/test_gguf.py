from slm_intent_lora import gguf
from slm_intent_lora.labels import LABELS


def test_grammar_is_the_alternation_of_all_labels():
    assert gguf.GRAMMAR.startswith('root ::= "activate_my_card" | ')
    assert gguf.GRAMMAR.count(" | ") == len(LABELS) - 1
    assert all(f'"{label}"' in gguf.GRAMMAR for label in LABELS)


def test_parse_is_exact_after_stripping_whitespace():
    assert gguf.parse(" card_arrival\n") == "card_arrival"
    assert gguf.parse("Card_arrival") is None
    assert gguf.parse("card_arrival.") is None


def test_cpu_backend_disables_every_offload_device():
    assert gguf.BACKENDS["cpu"] == ["--device", "none", "-ngl", "0"]


def test_evaluate_writes_one_row_per_query_and_resumes(tmp_path, monkeypatch):
    calls = []

    def fake_request(url, ids, grammar):
        calls.append(ids)
        return "card_arrival", "eos", 12.0

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, add_special_tokens):
            return {"input_ids": [len(text)]}

    monkeypatch.setattr(gguf, "request", fake_request)
    rows = [{"id": f"val-{i}", "text": "x" * i, "label": "card_arrival"} for i in range(3)]
    out = tmp_path / "e.jsonl"
    gguf.evaluate("url", FakeTokenizer(), rows[:2], True, out)
    gguf.evaluate("url", FakeTokenizer(), rows, True, out)
    assert len(out.read_text().splitlines()) == 3
    assert len(calls) == (1 + 2) + (1 + 1)  # one warm-up per run; each query sent once
