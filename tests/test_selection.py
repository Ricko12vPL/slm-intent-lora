from slm_intent_lora.selection import choose


def counts(seed0, seed1):
    """Correct answers per epoch 1, 2, 3 for each seed."""
    return {(s, e): c for s, row in enumerate((seed0, seed1)) for e, c in zip((1, 2, 3), row, strict=True)}


def test_best_mean_epoch_then_better_seed():
    assert choose(counts((800, 900, 880), (810, 890, 905))) == {
        "epoch": 2,
        "primary_seed": 0,
        "other_seed": 1,
    }
    assert choose(counts((800, 880, 900), (810, 890, 905))) == {
        "epoch": 3,
        "primary_seed": 1,
        "other_seed": 0,
    }


def test_epoch_tie_goes_to_the_earlier_epoch():
    # Epochs 2 and 3 both sum to 1,790.
    assert choose(counts((800, 900, 890), (810, 890, 900)))["epoch"] == 2


def test_seed_tie_goes_to_seed_0():
    assert choose(counts((800, 900, 880), (810, 900, 870))) == {
        "epoch": 2,
        "primary_seed": 0,
        "other_seed": 1,
    }


def test_mean_decides_not_the_single_best_adapter():
    # seed 1 epoch 3 is the best single adapter, but epoch 2 has the higher mean.
    assert choose(counts((800, 900, 850), (810, 895, 940)))["epoch"] == 2


def test_verify_rejects_a_changed_file(tmp_path):
    import json

    import pytest

    from slm_intent_lora.selection import sha256, verify

    f = tmp_path / "adapter.bin"
    f.write_bytes(b"weights")
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"sha256": {str(f): sha256(f)}}))
    assert verify(record) == {str(f): sha256(f)}
    f.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="changed"):
        verify(record)
