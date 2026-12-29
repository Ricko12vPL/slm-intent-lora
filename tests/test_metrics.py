import pytest

from slm_intent_lora import metrics
from slm_intent_lora.labels import LABELS

A, B, C = LABELS[0], LABELS[1], LABELS[2]


def test_accuracy():
    assert metrics.accuracy([A, B, C, A], [A, B, A, A]) == 0.75


def test_accuracy_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        metrics.accuracy([A], [A, B])


def test_macro_f1_averages_over_all_77_labels():
    # F1(A) = F1(B) = 2/3; the 75 labels that never occur score 0.
    assert metrics.macro_f1([A, A, B], [A, B, B]) == pytest.approx((2 / 3 + 2 / 3) / 77)


def test_macro_f1_perfect_on_all_labels():
    assert metrics.macro_f1(list(LABELS), list(LABELS)) == 1.0


def test_bootstrap_ci_of_perfect_predictions_is_degenerate():
    gold = [A, B, C] * 10
    assert metrics.bootstrap_ci(metrics.accuracy, gold, gold, resamples=200) == (1.0, 1.0)


def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    gold = [A, B, C, A, B] * 20
    pred = [A, B, A, A, C] * 20
    first = metrics.bootstrap_ci(metrics.accuracy, gold, pred, resamples=500)
    assert first == metrics.bootstrap_ci(metrics.accuracy, gold, pred, resamples=500)
    assert first[0] < metrics.accuracy(gold, pred) < first[1]


def test_paired_difference_of_perfect_against_all_wrong():
    gold = [A, B] * 10
    assert metrics.paired_difference_ci(gold, gold, [C] * 20, resamples=200) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    ("only_a", "only_b", "expected"),
    [(0, 5, 2 / 32), (1, 9, 2 * 11 / 1024), (3, 3, 1.0), (0, 0, 1.0)],
)
def test_mcnemar_exact(only_a, only_b, expected):
    # Build pairs: only_a queries where a is right and b wrong, only_b the reverse, 4 both right.
    gold = [A] * (only_a + only_b + 4)
    pred_a = [A] * only_a + [B] * only_b + [A] * 4
    pred_b = [B] * only_a + [A] * only_b + [A] * 4
    assert metrics.mcnemar_exact(gold, pred_a, pred_b) == pytest.approx(expected)


def test_mcnemar_is_symmetric():
    gold = [A] * 12
    pred_a = [A] * 2 + [B] * 8 + [A] * 2
    pred_b = [B] * 2 + [A] * 8 + [A] * 2
    assert metrics.mcnemar_exact(gold, pred_a, pred_b) == metrics.mcnemar_exact(gold, pred_b, pred_a)


def test_holm():
    assert metrics.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one():
    assert metrics.holm([0.5, 0.9]) == [1.0, 1.0]


def test_invalid_prediction_is_wrong_and_no_false_positive():
    # Gold A, A, B; predictions A, invalid, B. F1(A) = 2/3 (one miss), F1(B) = 1, nothing else.
    assert metrics.accuracy([A, A, B], [A, None, B]) == pytest.approx(2 / 3)
    assert metrics.macro_f1([A, A, B], [A, None, B]) == pytest.approx((2 / 3 + 1) / 77)


def test_intervals_and_mcnemar_accept_invalid_predictions():
    gold = [A, B] * 10
    assert metrics.bootstrap_ci(metrics.macro_f1, gold, [None] * 20, resamples=50) == (0.0, 0.0)
    assert metrics.paired_difference_ci(gold, gold, [None] * 20, resamples=50) == (1.0, 1.0, 1.0)
    assert metrics.mcnemar_exact(gold, gold, [None] * 20) < 0.001


def test_per_label_f1_counts_invalid_as_wrong():
    f1 = metrics.per_label_f1([A, A, B], [A, None, B])
    assert f1[A] == pytest.approx(2 / 3)
    assert f1[B] == 1.0
    assert f1[C] == 0.0
    assert list(f1) == list(LABELS)
