from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sortino


# The documentation gives no formula for the Sortino ratio, so no numeric value is asserted.
# These tests cover only the documented input requirement and return type.

MIN_DATE = datetime(2024, 1, 1)
MAX_DATE = datetime(2024, 3, 1)


def _trades(profits):
    return pd.DataFrame({"profit_abs": profits})


@pytest.mark.parametrize(
    "profits",
    [
        [10.0, -5.0, 20.0, -15.0, 8.0],
        [-10.0, -25.0, 5.0, -3.0],
        [100.0, -1.0, 50.0, -2.0, 75.0],
    ],
)
def test_returns_finite_float_with_only_profit_abs_column(profits):
    result = calculate_sortino(_trades(profits), MIN_DATE, MAX_DATE, 1000.0)

    assert isinstance(result, float)  # the signature declares -> float; no arithmetic needed
    assert np.isfinite(result)  # ordinary input with unequal losses; no arithmetic needed


def test_missing_profit_abs_column_is_rejected():
    trades = pd.DataFrame({"other_column": [10.0, -5.0, 20.0, -15.0]})

    # profit_abs is documented as required; the exception type is not specified
    with pytest.raises(Exception):
        calculate_sortino(trades, MIN_DATE, MAX_DATE, 1000.0)


# NOT SETTLED: No formula is given for the Sortino ratio; what are the target return or risk-free rate, the downside deviation definition (which observations and what denominator), and the annualization factor or days per year?
# NOT SETTLED: The return series and period are undefined; are returns per trade or per day, relative to starting_balance or to the running balance, and how do min_date and max_date set the period length?
