import json

import numpy as np
import pytest

from slm_intent_lora import final, metrics
from slm_intent_lora.labels import LABELS

A, B = LABELS[0], LABELS[1]


@pytest.mark.parametrize(
    ("difference", "ci", "p_holm", "expected"),
    [
        (0.05, (0.02, 0.08), 0.001, "better"),
        (-0.05, (-0.08, -0.02), 0.001, "worse"),
        (0.05, (-0.01, 0.08), 0.001, "not resolved"),  # interval includes 0
        (0.05, (0.02, 0.08), 0.06, "not resolved"),  # Holm p too large
        (0.05, (0.02, 0.08), 0.05, "not resolved"),  # p must be strictly below 0.05
    ],
)
def test_claim_rule(difference, ci, p_holm, expected):
    assert final.verdict(difference, ci, p_holm) == expected


def test_comparisons_apply_holm_over_all_four_baselines():
    gold = [A] * 40
    pred = {final.PRIMARY: [A] * 40}
    for k, name in enumerate(final.BASELINES):
        pred[name] = [B] * (2 * k) + [A] * (40 - 2 * k)  # 0, 2, 4, 6 extra errors
    result = final.comparisons(gold, pred)
    raw = [metrics.mcnemar_exact(gold, pred[final.PRIMARY], pred[n]) for n in final.BASELINES]
    assert [result[n]["p_holm"] for n in final.BASELINES] == metrics.holm(raw)
    assert result["tfidf"]["verdict"] == "not resolved"  # no discordant pairs
    assert result["tfidf"]["difference"] == 0.0
    assert result["haiku-zs"]["difference"] == pytest.approx(6 / 40)


def write(path, ids):
    path.write_text("".join(json.dumps({"id": i, "pred": A}) + "\n" for i in ids))


def test_load_rejects_duplicate_and_missing_rows(tmp_path):
    gold_rows = [{"id": f"t{i}", "text": "", "label": A} for i in range(3)]
    good = tmp_path / "good.jsonl"
    write(good, ["t0", "t1", "t2"])
    assert set(final.load(good, gold_rows)) == {"t0", "t1", "t2"}
    duplicated = tmp_path / "dup.jsonl"
    write(duplicated, ["t0", "t1", "t2", "t2"])
    with pytest.raises(ValueError, match="4 rows, 3 unique"):
        final.load(duplicated, gold_rows)
    missing = tmp_path / "missing.jsonl"
    write(missing, ["t0", "t1"])
    with pytest.raises(ValueError, match="2 rows"):
        final.load(missing, gold_rows)


def test_api_cost_per_1000_queries():
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    traces = [{"usd": 0.05, "usage": usage}, {"usd": 0.0, "usage": {}}]
    cost = final.api_cost(traces, final.API_MODELS["haiku-zs"], n=2)
    assert cost["batch_usd_per_1000"] == pytest.approx(25.0)
    assert cost["standard_usd_per_1000"] == pytest.approx(1000 * 0.10 / 2)


def test_test_split_files_name_the_other_seed():
    paths = final.files("test")
    assert paths[final.OTHER_SEED].name == "gemma-lora-other-seed.jsonl"
    assert paths["gguf-q4-free"].as_posix() == "results/test/gguf/q4-cpu-free.jsonl"
    assert set(paths) == set(final.SYSTEMS)


def test_build_and_markdown_on_a_synthetic_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    few = np.random.default_rng(0)
    monkeypatch.setattr(metrics, "resample_indices", lambda n, *args: few.integers(0, n, size=(50, n)))
    gold_rows = [{"id": f"v{i}", "text": "", "label": A if i % 2 else B} for i in range(20)]
    base = tmp_path / "results" / "val"
    (base / "lora").mkdir(parents=True)
    (base / "gguf").mkdir()
    (base / "api").mkdir()
    (base / "lora_selection.json").write_text(json.dumps({"other_seed": 0, "epoch": 3}))
    for name, path in final.files("val").items():
        wrong = 0 if name == final.PRIMARY else 4
        rows = [
            {"id": r["id"], "pred": (B if r["label"] == A else A) if i < wrong else r["label"]}
            for i, r in enumerate(gold_rows)
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    usage = {"input_tokens": 10, "output_tokens": 2}
    for model in final.API_MODELS.values():
        (base / "api" / f"{model}.jsonl").write_text(json.dumps({"usd": 0.001, "usage": usage}) + "\n")
    result = final.build("val", gold_rows, excluded={"v0", "v1"})
    assert result["systems"][final.PRIMARY]["accuracy"] == 1.0
    assert result["systems"]["tfidf"]["accuracy"] == 0.8
    assert result["without_near_duplicates"]["tfidf"]["n"] == 18
    assert result["comparisons"]["tfidf"]["difference"] == pytest.approx(0.2)
    assert result["agreement_gguf_q4_with_primary"] == 0.8
    assert result["api_cost"]["opus-zs"]["batch_usd_per_1000"] == pytest.approx(0.05)
    text = final.markdown(result)
    assert "## Primary comparisons" in text
    assert "(n = 18)" in text
