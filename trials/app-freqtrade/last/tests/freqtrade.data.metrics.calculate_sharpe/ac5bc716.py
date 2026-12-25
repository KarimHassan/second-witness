from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sharpe


MIN_DATE = datetime(2024, 1, 1)
MAX_DATE = datetime(2024, 1, 31)
STARTING_BALANCE = 1000.0


def _trades():
    return pd.DataFrame(
        {
            "profit_abs": [10.0, -5.0, 20.0, -2.0, 7.0],
            "open_date": pd.to_datetime(
                ["2024-01-02", "2024-01-05", "2024-01-09", "2024-01-15", "2024-01-22"],
                utc=True,
            ),
            "close_date": pd.to_datetime(
                ["2024-01-03", "2024-01-07", "2024-01-12", "2024-01-18", "2024-01-28"],
                utc=True,
            ),
        }
    )


def test_returns_float_for_ordinary_trades():
    result = calculate_sharpe(_trades(), MIN_DATE, MAX_DATE, STARTING_BALANCE)

    # The signature promises a float. No formula is given, so the value is not checked.
    assert isinstance(result, float)
    # Varied, non-zero profits over a non-zero period give an ordinary, finite ratio.
    assert np.isfinite(result)


def test_requires_profit_abs_column():
    trades = _trades().drop(columns=["profit_abs"])

    # The documentation states that the profit_abs column is required.
    with pytest.raises(Exception):
        calculate_sharpe(trades, MIN_DATE, MAX_DATE, STARTING_BALANCE)


# NOT SETTLED: "Calculate sharpe" gives no formula, so which return series (per trade or per day, relative to which balance), risk-free rate, standard deviation estimator and annualization factor (e.g. 252 or 365) should be used?
# NOT SETTLED: min_date, max_date and starting_balance are undocumented, so do the dates define the period (inclusive of both end days?) or filter trades, and is starting_balance the fixed denominator for every return or compounded with earlier profits?
