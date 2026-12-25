from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sortino

# The documentation gives no equation, annualisation factor or downside-deviation
# formula, so no exact non-zero value is asserted. These tests check only properties
# of a Sortino ratio with a target return of 0:
#     sortino = k * mean(returns) / downside_deviation(returns),  k > 0

MIN_DATE = datetime(2024, 1, 1)
MAX_DATE = datetime(2024, 1, 31)
BALANCE = 1000.0

# sum = 100 - 20 + 60 - 40 + 30 - 10 = 120
PROFITS = [100.0, -20.0, 60.0, -40.0, 30.0, -10.0]


def _sortino(profits, balance=BALANCE):
    trades = pd.DataFrame({"profit_abs": profits})
    return calculate_sortino(trades, MIN_DATE, MAX_DATE, balance)


def test_net_profit_gives_positive_finite_ratio():
    # mean = 120 / 6 = 20 > 0, and there are losses, so the ratio is > 0
    result = _sortino(PROFITS)
    assert np.isfinite(result)
    assert result > 0


def test_net_loss_gives_negative_finite_ratio():
    # negated profits: sum = -120, mean = -20 < 0, so the ratio is < 0
    result = _sortino([-p for p in PROFITS])
    assert np.isfinite(result)
    assert result < 0


def test_break_even_gives_zero():
    # sum = 50 - 20 + 10 - 40 = 0, so mean = 0 and the ratio is 0
    assert _sortino([50.0, -20.0, 10.0, -40.0]) == pytest.approx(0.0, abs=1e-9)


def test_scaling_profits_and_balance_together_changes_nothing():
    # (7 * profit) / (7 * balance) = profit / balance
    scaled = _sortino([7.0 * p for p in PROFITS], 7.0 * BALANCE)
    assert scaled == pytest.approx(_sortino(PROFITS))


def test_starting_balance_cancels_out():
    # every return is multiplied by 1/5, which cancels between numerator and denominator
    assert _sortino(PROFITS, 5.0 * BALANCE) == pytest.approx(_sortino(PROFITS))


def test_larger_gain_with_same_losses_raises_ratio():
    # sum rises from 120 to 100 + 120 = 220; losses (-20, -40, -10) are unchanged
    better = [200.0] + PROFITS[1:]
    assert _sortino(better) > _sortino(PROFITS)


# LOOKS WRONG: the docstring states no equation, target return or cited source, I would expect all of them, and without them these tests check general properties only and do not show that the returned value is correct.
# NOT SETTLED: the return series and annualisation are unstated; are returns per trade or per day over min_date to max_date, and is the ratio scaled by sqrt(365), sqrt(252) or not at all?
# NOT SETTLED: downside deviation is undefined; is it the root mean square of min(return, 0) over all returns, or the standard deviation of the negative returns only?
