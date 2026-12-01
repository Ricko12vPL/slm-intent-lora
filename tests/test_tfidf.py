from slm_intent_lora import tfidf


def test_grid_order_puts_the_smaller_setting_first():
    assert tfidf.GRID[0] == ("word", 1.0)
    assert tfidf.GRID[-1] == ("word+char", 100.0)


def test_select_breaks_ties_by_grid_order():
    scores = [("word", 1.0, 0.8), ("word", 10.0, 0.9), ("word+char", 1.0, 0.9)]
    assert tfidf.select(scores) == ("word", 10.0)


def test_fit_predict_learns_a_separable_toy_task():
    train = [
        {"id": str(i), "text": t, "label": lab}
        for i, (t, lab) in enumerate(
            [
                ("card not arrived", "card_arrival"),
                ("where is my card", "card_arrival"),
                ("pin is blocked", "pin_blocked"),
                ("my pin got blocked", "pin_blocked"),
            ]
            * 3
        )
    ]
    rows = [{"id": "q", "text": "blocked pin", "label": "pin_blocked"}]
    assert tfidf.fit_predict("word+char", 10.0, train, rows) == ["pin_blocked"]
