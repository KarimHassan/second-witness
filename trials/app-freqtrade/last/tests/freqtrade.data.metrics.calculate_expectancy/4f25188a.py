import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_expectancy

# The documentation gives no formula for either returned value, so these tests
# check only the documented inputs and return shape, not the numbers.


def _trades(profits):
    return pd.DataFrame(
        {
            "close_date": pd.date_range("2024-01-01", periods=len(profits), freq="D", tz="UTC"),
            "profit_abs": np.array(profits, dtype=float),
        }
    )


@pytest.mark.parametrize(
    "profits",
    [
        [10.0, -5.0, 20.0, -10.0],  # mixed, net gain: 10 - 5 + 20 - 10 = 15
        [-10.0, 5.0, -20.0, 10.0],  # mixed, net loss: -10 + 5 - 20 + 10 = -15
        [0.5, -0.25, 0.75],  # fractional, net gain: 0.5 - 0.25 + 0.75 = 1.0
    ],
)
def test_returns_pair_of_floats(profits):
    result = calculate_expectancy(_trades(profits))

    assert isinstance(result, tuple)
    assert len(result) == 2  # (expectancy, expectancy_ratio)
    assert isinstance(result[0], float)
    assert isinstance(result[1], float)


def test_accepts_trades_with_additional_columns():
    trades = _trades([10.0, -5.0, 20.0, -10.0])
    trades["pair"] = ["ETH/BTC", "XRP/BTC", "ETH/BTC", "LTC/BTC"]

    result = calculate_expectancy(trades)

    assert len(result) == 2  # (expectancy, expectancy_ratio)
    assert all(isinstance(value, float) for value in result)


# NOT SETTLED: "expectancy" has no formula or unit, so what exactly is computed from profit_abs (for example per trade or over all trades, and how is close_date used)?
# NOT SETTLED: "expectancy_ratio" has no formula, so which numerator and denominator define it, and what value should it take when there are no losing trades?
