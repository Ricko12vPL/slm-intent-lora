from types import SimpleNamespace as NS

import pytest

from slm_intent_lora import api, config, prompts


def test_parse_accepts_light_formatting_only():
    assert api.parse("card_arrival") == "card_arrival"
    assert api.parse("  `Card_Arrival`.\n") == "card_arrival"
    assert api.parse('"top_up_failed"') == "top_up_failed"
    assert api.parse("The label is card_arrival") is None
    assert api.parse("card arrival") is None
    assert api.parse("") is None


def test_params_follow_the_protocol():
    haiku = api.params(config.HAIKU, "hi")
    opus = api.params(config.OPUS, "hi")
    assert haiku["thinking"] == {"type": "disabled"} and "thinking" not in opus
    assert (haiku["max_tokens"], opus["max_tokens"]) == (64, 2048)
    assert haiku["system"][0]["text"] == prompts.ZERO_SHOT_SYSTEM
    assert haiku["output_config"] == opus["output_config"] == {"effort": "low"}


def test_usd_at_batch_rates():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert api.usd(config.OPUS, usage) == pytest.approx((4 + 20) / 2)
    assert api.usd(config.OPUS, usage, batch=False) == pytest.approx(24)
    assert api.usd(config.HAIKU, {"cache_read_input_tokens": 1_000_000}) == pytest.approx(0.005)


def rows(n):
    return [{"id": f"val-{i:05d}", "text": f"query {i}", "label": "card_arrival"} for i in range(n)]


def message(text, output_tokens=3):
    usage = NS(
        input_tokens=20,
        output_tokens=output_tokens,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=600,
    )
    return NS(
        content=[NS(type="thinking"), NS(type="text", text=text)],
        stop_reason="end_turn",
        usage=usage,
        model="served-name",
    )


class FakeBatches:
    def __init__(self, answer="card_arrival", fail_ids=()):
        self.created, self.answer, self.fail_ids, self.store = [], answer, set(fail_ids), {}

    def create(self, requests):
        batch_id = f"batch{len(self.created)}"
        self.created.append(requests)
        self.store[batch_id] = requests
        return NS(id=batch_id)

    def retrieve(self, batch_id):
        return NS(processing_status="ended")

    def results(self, batch_id):
        for r in self.store[batch_id]:
            if r["custom_id"] in self.fail_ids:
                yield NS(custom_id=r["custom_id"], result=NS(type="errored"))
            else:
                yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=message(self.answer)))


def client(batches):
    return NS(messages=NS(batches=batches))


def test_generate_writes_traces_settles_and_skips_done(tmp_path):
    batches = FakeBatches(fail_ids={"val-00001"})
    out, ledger = tmp_path / "t.jsonl", api.Ledger(tmp_path / "ledger.jsonl")
    api.generate(client(batches), client(batches), config.HAIKU, rows(3), out, ledger, wait=lambda s: None)
    api.generate(client(batches), client(batches), config.HAIKU, rows(3), out, ledger, wait=lambda s: None)
    # The second run re-sends only the failed query.
    assert [len(r) for r in batches.created] == [3, 1]
    traces = api.read_traces(out)
    assert sum(t["result"] == "succeeded" for t in traces) == 2
    assert ledger.committed() == pytest.approx(sum(t["usd"] for t in traces))
    assert not ledger.pending()


def test_pending_batch_is_collected_not_resent(tmp_path):
    batches = FakeBatches()
    ledger = api.Ledger(tmp_path / "ledger.jsonl")
    attempt = ledger.reserve(f"{config.HAIKU}:val-00000", 1.0)
    batch_id = api.submit(client(batches), config.HAIKU, rows(2))
    ledger.note_batch(attempt, batch_id)  # the run stopped here
    out = tmp_path / "t.jsonl"
    api.generate(client(batches), client(batches), config.HAIKU, rows(2), out, ledger, wait=lambda s: None)
    assert len(batches.created) == 1
    assert len(api.read_traces(out)) == 2


def test_budget_cap_blocks_a_batch(tmp_path):
    ledger = api.Ledger(tmp_path / "ledger.jsonl", budget=0.0001)
    with pytest.raises(api.BudgetExceeded):
        api.generate(
            client(FakeBatches()),
            client(FakeBatches()),
            config.OPUS,
            rows(5),
            tmp_path / "t.jsonl",
            ledger,
            wait=lambda s: None,
        )


def test_worst_case_covers_billed_cost():
    part = rows(4)
    worst = api.worst_case_usd(config.OPUS, part)
    billed = 4 * api.usd(
        config.OPUS, {"input_tokens": 20, "cache_read_input_tokens": 600, "output_tokens": 2048}
    )
    assert worst > billed


def test_predictions_mark_invalid_and_missing():
    traces = [
        {"id": "val-00000", "text": "card_arrival", "stop_reason": "end_turn"},
        {"id": "val-00001", "text": "card_arrival", "stop_reason": "max_tokens"},
        {"id": "val-00002", "text": "no idea", "stop_reason": "end_turn"},
    ]
    preds = api.predictions(rows(4), traces)
    assert [p["pred"] for p in preds] == ["card_arrival", None, None, None]
    assert [p["valid"] for p in preds] == [True, False, False, False]
