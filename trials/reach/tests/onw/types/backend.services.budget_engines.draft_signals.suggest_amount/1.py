import numpy as np
import pytest

from backend.services.budget_engines.draft_signals import suggest_amount


def test_no_history_returns_zero():
    # no months -> documented 0.0
    assert suggest_amount([]) == 0.0


def test_single_month_returns_that_month():
    # median of [125.0] = 125.0
    assert suggest_amount([125.0]) == pytest.approx(125.0)


def test_odd_count_returns_middle_value():
    # sorted [100, 200, 900] -> middle = 200
    assert suggest_amount([100.0, 200.0, 900.0]) == pytest.approx(200.0)


def test_unsorted_input_uses_sorted_median():
    # sorted [10, 20, 30, 40, 50] -> middle = 30
    assert suggest_amount([50.0, 10.0, 30.0, 40.0, 20.0]) == pytest.approx(30.0)


def test_two_months_takes_lower_value():
    # sorted [100, 300] -> lower-middle = 100 (not the midpoint 200)
    assert suggest_amount([300.0, 100.0]) == pytest.approx(100.0)


def test_even_count_takes_lower_middle():
    # sorted [10, 20, 80, 90] -> middles 20 and 80 -> lower = 20
    assert suggest_amount([90.0, 20.0, 10.0, 80.0]) == pytest.approx(20.0)


def test_one_holiday_month_does_not_inflate():
    # sorted [200, 205, 210, 215, 5000] -> middle = 210 (mean would be 1166)
    assert suggest_amount([200.0, 210.0, 5000.0, 205.0, 215.0]) == pytest.approx(210.0)


def test_annual_payment_in_a_year_does_not_inflate():
    # eleven months of 40 and one of 1200; 6th of 12 sorted values = 40
    assert suggest_amount([40.0] * 11 + [1200.0]) == pytest.approx(40.0)


def test_repeated_values():
    # sorted [50, 50, 50, 70, 90, 90] -> lower-middle (3rd) = 50
    assert suggest_amount([90.0, 50.0, 70.0, 50.0, 90.0, 50.0]) == pytest.approx(50.0)


def test_cent_amounts_even_count():
    # sorted [12.34, 56.78, 91.01, 99.99] -> lower-middle = 56.78
    assert suggest_amount([99.99, 12.34, 91.01, 56.78]) == pytest.approx(56.78)


@pytest.mark.parametrize("n", list(range(1, 25)))
def test_matches_lower_median_and_is_an_observed_value(n):
    rng = np.random.default_rng(n)
    # whole-unit amounts in [1, 10000)
    amounts = [float(v) for v in rng.integers(1, 10000, size=n)]
    # lower median = element at zero-based index (n - 1) // 2 of the sorted values
    expected = sorted(amounts)[(n - 1) // 2]
    result = suggest_amount(list(amounts))
    assert result == pytest.approx(expected)
    assert result in amounts
