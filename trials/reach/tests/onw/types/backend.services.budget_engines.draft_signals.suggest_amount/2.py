import numpy as np
import pytest

from backend.services.budget_engines.draft_signals import suggest_amount


def test_empty_history_returns_zero():
    # no history -> 0.0
    assert suggest_amount([]) == 0.0


def test_single_month_returns_that_month():
    # median of [42.5] = 42.5
    assert suggest_amount([42.5]) == 42.5


def test_odd_count_sorted_returns_middle():
    # sorted [10, 20, 90] -> middle = 20
    assert suggest_amount([10.0, 20.0, 90.0]) == 20.0


def test_odd_count_unsorted_returns_median():
    # sorted [100, 200, 300, 400, 500] -> middle = 300
    assert suggest_amount([500.0, 100.0, 300.0, 200.0, 400.0]) == 300.0


def test_even_count_takes_lower_middle():
    # sorted [10, 20, 30, 40] -> lower-middle = 20 (not (20 + 30) / 2 = 25)
    assert suggest_amount([10.0, 20.0, 30.0, 40.0]) == 20.0


def test_even_count_unsorted_takes_lower_middle():
    # sorted [15, 35, 55, 75, 95, 115] -> lower-middle = 55
    assert suggest_amount([95.0, 15.0, 115.0, 55.0, 35.0, 75.0]) == 55.0


def test_two_months_takes_smaller():
    # sorted [100, 900] -> lower-middle = 100
    assert suggest_amount([900.0, 100.0]) == 100.0


def test_single_outlier_does_not_inflate_result():
    # sorted [200, 205, 210, 215, 5000] -> middle = 210 (mean would be 1166)
    assert suggest_amount([200.0, 5000.0, 210.0, 205.0, 215.0]) == 210.0


def test_repeated_values():
    # sorted [50, 50, 50, 80] -> lower-middle = 50
    assert suggest_amount([50.0, 80.0, 50.0, 50.0]) == 50.0


def test_fractional_amounts_are_returned_as_they_occurred():
    # sorted [12.34, 56.78, 90.12] -> middle = 56.78
    assert suggest_amount([90.12, 12.34, 56.78]) == 56.78


@pytest.mark.parametrize("n", list(range(1, 14)))
def test_matches_lower_median_for_many_lengths(n):
    rng = np.random.default_rng(n)
    values = [float(v) for v in rng.uniform(1.0, 1000.0, size=n)]
    # lower median = element at zero-based index (n - 1) // 2 of the sorted values
    expected = sorted(values)[(n - 1) // 2]
    result = suggest_amount(values)
    assert result == expected
    assert result in values


# NOT SETTLED: The sign of spend is unstated, and it changes which middle value is "lower" for even counts; are monthly_amounts positive spend figures or negative outflows, and how should net-refund months be treated?
