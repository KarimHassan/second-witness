import numpy as np
import pytest

from backend.services.budget_engines.draft_signals import suggest_amount


def test_no_history_returns_zero():
    # no months -> documented 0.0
    assert suggest_amount([]) == 0.0


def test_single_month_is_that_month():
    # median of [125.5] = 125.5
    assert suggest_amount([125.5]) == pytest.approx(125.5)


def test_odd_count_sorted():
    # sorted [10, 20, 90]; middle = 20 (mean would be 40)
    assert suggest_amount([10.0, 20.0, 90.0]) == pytest.approx(20.0)


def test_odd_count_unsorted():
    # sorted [100, 200, 300, 400, 500]; middle = 300
    assert suggest_amount([500.0, 100.0, 400.0, 200.0, 300.0]) == pytest.approx(300.0)


def test_two_months_takes_lower():
    # sorted [100, 200]; lower-middle = 100 (midpoint would be 150)
    assert suggest_amount([200.0, 100.0]) == pytest.approx(100.0)


def test_even_count_takes_lower_middle():
    # sorted [10, 20, 70, 80]; lower-middle = 20 (midpoint would be 45)
    assert suggest_amount([80.0, 10.0, 70.0, 20.0]) == pytest.approx(20.0)


def test_twelve_months_takes_sixth_smallest():
    # sorted 10..120 in steps of 10; lower-middle is the 6th value = 60
    amounts = [120.0, 10.0, 110.0, 20.0, 100.0, 30.0,
               90.0, 40.0, 80.0, 50.0, 70.0, 60.0]
    assert suggest_amount(amounts) == pytest.approx(60.0)


def test_one_large_payment_does_not_inflate():
    # sorted [40, 45, 50, 55, 1200]; middle = 50
    assert suggest_amount([45.0, 1200.0, 40.0, 55.0, 50.0]) == pytest.approx(50.0)


def test_repeated_values():
    # sorted [30, 30, 30, 90]; lower-middle = 30
    assert suggest_amount([30.0, 90.0, 30.0, 30.0]) == pytest.approx(30.0)


def test_zero_spend_months_are_history():
    # sorted [0, 0, 60]; middle = 0
    assert suggest_amount([60.0, 0.0, 0.0]) == pytest.approx(0.0)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 8, 23, 24])
def test_result_is_lower_median_of_random_history(size):
    rng = np.random.default_rng(size)
    amounts = [float(x) for x in rng.integers(1, 10_000, size=size)]
    # lower-middle index of the sorted values = (size - 1) // 2
    expected = sorted(amounts)[(size - 1) // 2]
    result = suggest_amount(list(amounts))
    assert result == pytest.approx(expected)
    # the documentation promises a figure that actually occurred
    assert result in amounts
