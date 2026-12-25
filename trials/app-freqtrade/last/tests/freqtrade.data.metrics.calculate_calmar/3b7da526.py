import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_calmar


MIN_DATE = datetime(2024, 1, 1)
MAX_DATE = datetime(2024, 3, 1)
STARTING_BALANCE = 1000.0


def _trades(profits):
    # Only the two documented columns: close_date and profit_abs.
    return pd.DataFrame(
        {
            "close_date": pd.date_range("2024-01-05", periods=len(profits), freq="7D", tz="UTC"),
            "profit_abs": np.array(profits, dtype=float),
        }
    )


@pytest.mark.parametrize(
    "profits",
    [
        [100.0, -50.0, 80.0, -20.0, 40.0],
        [-100.0, 30.0, -60.0, 10.0],
        [50.0, -200.0, 25.0],
    ],
)
def test_returns_finite_float_from_documented_columns(profits):
    result = calculate_calmar(_trades(profits), MIN_DATE, MAX_DATE, STARTING_BALANCE)

    # The signature promises a float. No numeric formula is documented,
    # so no particular value is asserted.
    assert isinstance(result, float)
    assert math.isfinite(result)


def test_same_inputs_give_same_result():
    trades = _trades([100.0, -50.0, 80.0, -20.0, 40.0])

    first = calculate_calmar(trades, MIN_DATE, MAX_DATE, STARTING_BALANCE)
    second = calculate_calmar(trades.copy(), MIN_DATE, MAX_DATE, STARTING_BALANCE)

    # Identical data and arguments: the expected difference is 0.
    assert second == pytest.approx(first)


# NOT SETTLED: No Calmar formula is given, so which return (simple, mean daily or compounded), drawdown (relative or absolute) and annualisation (365, 252 or other days) should be used?
# NOT SETTLED: The role of min_date and max_date is undocumented, so do they define the period used for annualising, and what should happen when either is None?
