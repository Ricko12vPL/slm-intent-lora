from slm_intent_lora import gguf_report


def test_latency_percentiles():
    rows = {f"v{i}": {"ms": float(ms)} for i, ms in enumerate(range(1, 101))}
    assert gguf_report.latency(rows) == {"p50": 50.5, "p95": 95.0}


def test_agreement_counts_matching_invalid_outputs_as_agreement():
    assert gguf_report.agreement(["a", "b", None, "c"], ["a", "x", None, "c"]) == 0.75
