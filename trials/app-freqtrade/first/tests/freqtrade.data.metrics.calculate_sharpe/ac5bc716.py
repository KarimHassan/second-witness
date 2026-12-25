# No Sharpe equation, return period, risk-free rate, standard-deviation convention
# or annualisation factor is documented. An exact expected value would be a guess,
# so these tests check only relationships. They do NOT verify the numeric result.
# pandas is imported only because the signature requires a DataFrame.
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sharpe


MIN_DATE = datetime(2024, 1, 1)
MAX_DATE = datetime(2024, 1, 11)  # 10 days after MIN_DATE


def _sharpe(profits, starting_balance=1000.0):
    trades = pd.DataFrame({"profit_abs": profits})
    return calculate_sharpe(trades, MIN_DATE, MAX_DATE, starting_balance)


def test_returns_finite_scalar_for_ordinary_input():
    result = _sharpe([10.0, -5.0, 20.0, 3.0])

    assert np.isscalar(result)
    assert np.isfinite(result)


def test_large_consistent_gains_give_positive_ratio():
    # Returns are 100/1000 = 0.10, 110/1000 = 0.11, 120/1000 = 0.12.
    # All are large gains, so the excess return is taken to be positive.
    assert _sharpe([100.0, 110.0, 120.0]) > 0


def test_consistent_losses_give_negative_ratio():
    # Returns are -0.10, -0.11, -0.12, so the mean is below any non-negative benchmark.
    assert _sharpe([-100.0, -110.0, -120.0]) < 0


def test_invariant_to_currency_scale():
    # 10/1000 = 1000/100000 = 0.01, and likewise for every other trade.
    base = _sharpe([10.0, -5.0, 20.0, 3.0], starting_balance=1000.0)
    scaled = _sharpe([1000.0, -500.0, 2000.0, 300.0], starting_balance=100000.0)

    assert scaled == pytest.approx(base)


def test_invariant_to_trade_order_when_only_profits_are_given():
    original = _sharpe([10.0, -5.0, 20.0, 3.0])
    reordered = _sharpe([3.0, 20.0, -5.0, 10.0])

    assert reordered == pytest.approx(original)


def test_higher_profit_with_same_dispersion_gives_higher_ratio():
    # The second series adds 5 to every trade: same spread, higher mean.
    lower = _sharpe([10.0, -5.0, 20.0, 3.0])
    higher = _sharpe([15.0, 0.0, 25.0, 8.0])

    assert higher > lower


def test_wider_dispersion_with_same_total_gives_lower_ratio():
    # Both total 60 over the same dates: mean 20 per trade.
    # The second series has the larger spread, so its ratio must be smaller.
    narrow = _sharpe([19.0, 20.0, 21.0])
    wide = _sharpe([5.0, 20.0, 35.0])

    assert narrow > wide


# LOOKS WRONG: the request refers to a "documented equation" and cited definitions, but the docstring only says "Calculate sharpe"; I would expect a formula or citation, without which correctness cannot be established.

# NOT SETTLED: the return and risk definition; are returns per trade or per day (including days without trades), relative to starting_balance or running equity, and is the standard deviation population or sample?
# NOT SETTLED: the annualisation and benchmark; is the ratio annualised (by 365, 252 or another factor, using min_date and max_date how), and what risk-free rate is subtracted?
