# pandas is imported only because the function's input has to be a DataFrame.
import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_csum


def make_trades(profits):
    # Rows are already in close_date order.
    # profit_percent holds decoy values, so summing it instead of profit_abs is detected.
    return pd.DataFrame(
        {
            "close_date": pd.date_range("2024-01-01", periods=len(profits), freq="D", tz="UTC"),
            "profit_percent": np.linspace(0.01, 0.02, len(profits)),
            "profit_abs": np.array(profits, dtype=float),
        }
    )


def test_min_and_max_of_cumulative_sum_with_default_balance():
    low, high = calculate_csum(make_trades([-2.0, 5.0, -7.0, 10.0]))
    # cumsum: -2, -2+5=3, 3-7=-4, -4+10=6
    assert low == pytest.approx(-4.0)  # min(-2, 3, -4, 6)
    assert high == pytest.approx(6.0)  # max(-2, 3, -4, 6)


def test_starting_balance_is_added_to_both_results():
    low, high = calculate_csum(make_trades([-2.0, 5.0, -7.0, 10.0]), starting_balance=100.0)
    assert low == pytest.approx(96.0)  # 100 + (-4)
    assert high == pytest.approx(106.0)  # 100 + 6


def test_extremes_are_not_taken_from_final_total():
    low, high = calculate_csum(make_trades([3.0, -8.0, 1.0]))
    # cumsum: 3, -5, -4
    assert low == pytest.approx(-5.0)
    assert high == pytest.approx(3.0)


def test_fractional_profits():
    low, high = calculate_csum(make_trades([0.5, -1.25, 2.0, -0.1]), starting_balance=10.0)
    # cumsum: 0.5, -0.75, 1.25, 1.15
    assert low == pytest.approx(9.25)  # 10 - 0.75
    assert high == pytest.approx(11.25)  # 10 + 1.25


def test_result_is_cumulative_not_single_trade_extremes():
    low, high = calculate_csum(make_trades([-1.0, -2.0, -3.0, 4.0, 5.0, 6.0]))
    # cumsum: -1, -3, -6, -2, 3, 9
    assert low == pytest.approx(-6.0)  # smallest single trade is -3
    assert high == pytest.approx(9.0)  # largest single trade is 6


def test_returns_pair():
    result = calculate_csum(make_trades([-1.0, 3.0]))
    assert isinstance(result, tuple)
    assert len(result) == 2
    # cumsum: -1, 2
    assert result == pytest.approx((-1.0, 2.0))


def test_empty_trades_raises_value_error():
    with pytest.raises(ValueError):
        calculate_csum(make_trades([]))


# LOOKS WRONG: the docstring says column profit_percent is required, but I would expect profit_abs, because the return is documented as the cumsum of profit_abs and a percentage cannot be meaningfully added to a starting balance.

# NOT SETTLED: whether the starting balance before the first trade counts as a low or high point; should all-winning trades give a minimum of starting_balance or of the balance after the first trade?
# NOT SETTLED: whether rows not ordered by close_date are sorted before accumulating; should the cumsum follow close_date order or row order?
