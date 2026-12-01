from slm_intent_lora import leak


def rows(prefix, items):
    return [{"id": f"{prefix}-{i}", "text": t, "label": lab} for i, (t, lab) in enumerate(items)]


def test_normalise():
    assert leak.normalise("  Where's my CARD?!  ") == "where s my card"
    assert leak.normalise("top_up failed") == "top up failed"


def test_exact_pairs_after_normalisation():
    a = rows("a", [("My card?", "x"), ("other", "y")])
    b = rows("b", [("my card", "x"), ("MY CARD!", "z"), ("else", "y")])
    pairs = leak.exact_pairs(a, b)
    assert [(x["id"], y["id"]) for x, y in pairs] == [("a-0", "b-0"), ("a-0", "b-1")]


def test_repeated_within_counts_every_copy():
    assert leak.repeated_within(rows("r", [("a b", "x"), ("A B", "y"), ("c", "x")])) == 2


def test_audit_counts_and_ids_only():
    fit = rows("fit", [("how do i activate my card", "activate_my_card"), ("i lost my phone", "lost")])
    val = rows("val", [("How do I activate my card?", "activate_my_card"), ("exchange rate today", "rate")])
    train = fit + val
    test = rows("test", [("how do i activate my card", "activate_my_card"), ("totally unrelated words", "z")])
    result = leak.audit(fit, val, train, test)
    assert result["exact"]["fit_val_pairs"] == 1
    assert result["exact"]["fit_val_pairs_same_label"] == 1
    assert result["exact"]["test_rows_with_exact_train_copy"] == 1
    assert result["near"]["val_rows_with_fit_near_duplicate"] == 1
    assert result["test_ids_with_train_near_duplicate"] == ["test-0"]
    assert "unrelated" not in str(result)
