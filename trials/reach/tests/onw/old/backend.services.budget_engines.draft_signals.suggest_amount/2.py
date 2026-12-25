import numpy as np
import pytest

from backend.services.budget_engines.draft_signals import suggest_amount


def test_no_history_returns_zero():
    assert suggest_amount([]) == 0.0  # no history -> documented 0.0


def test_single_month_returns_that_month():
    assert suggest_amount([42.5]) == 42.5  # sorted [42.5], middle = 42.5


def test_odd_count_returns_middle_value():
    # sorted [10, 20, 30], middle = 20
    assert suggest_amount([30.0, 10.0, 20.0]) == 20.0


def test_even_count_returns_lower_middle_not_average():
    # sorted [10, 20, 30, 40], lower-middle = 20 (midpoint average would be 25)
    assert suggest_amount([40.0, 10.0, 30.0, 20.0]) == 20.0


def test_two_months_returns_smaller():
    # sorted [100, 300], lower-middle = 100 (average would be 200)
    assert suggest_amount([300.0, 100.0]) == 100.0


def test_single_spike_does_not_inflate():
    # sorted [100, 100, 100, 100, 2500], middle = 100 (mean would be 580)
    assert suggest_amount([100.0, 100.0, 2500.0, 100.0, 100.0]) == 100.0


def test_annual_payment_in_twelve_months():
    # sorted: eleven 50s then 1200; lower-middle is the 6th value = 50
    months = [50.0] * 11 + [1200.0]
    assert suggest_amount(months) == 50.0


def test_twelve_distinct_months():
    # sorted 1..12, lower-middle is the 6th value = 6 (average would be 6.5)
    months = [12.0, 1.0, 11.0, 2.0, 10.0, 3.0, 9.0, 4.0, 8.0, 5.0, 7.0, 6.0]
    assert suggest_amount(months) == 6.0


def test_repeated_values_even_count():
    # sorted [5, 5, 9, 9], lower-middle = 5
    assert suggest_amount([9.0, 5.0, 9.0, 5.0]) == 5.0


def test_cent_values_returned_as_occurred():
    # sorted [12.34, 56.78, 90.12, 99.99], lower-middle = 56.78
    assert suggest_amount([99.99, 12.34, 90.12, 56.78]) == pytest.approx(56.78, abs=1e-9)


def test_zero_months_count_as_history():
    # sorted [0, 0, 80], middle = 0
    assert suggest_amount([80.0, 0.0, 0.0]) == 0.0


def test_input_list_is_not_reordered():
    # a suggestion is a read of history; the median of [3, 1, 2] is 2
    months = [3.0, 1.0, 2.0]
    assert suggest_amount(months) == 2.0


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 12, 13, 24])
def test_random_histories_match_lower_median(size):
    rng = np.random.default_rng(size)
    months = [float(v) for v in rng.integers(1, 10_000, size=size)]
    # lower median = sorted value at zero-based index (n - 1) // 2
    expected = sorted(months)[(size - 1) // 2]
    result = suggest_amount(list(months))
    assert result == expected
    assert result in months  # a figure that actually occurred


# NOT SETTLED: a net-refund history can give a negative median; should the suggested envelope amount be that negative figure or be floored at 0.0?
