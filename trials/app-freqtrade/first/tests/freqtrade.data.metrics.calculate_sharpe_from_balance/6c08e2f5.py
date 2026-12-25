# The documentation gives no equation, so no absolute Sharpe value is asserted here.
# These tests check properties of a mean-return / standard-deviation ratio.
# Passing them does NOT verify the numerical value, annualisation, risk-free rate or ddof.
import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sharpe_from_balance


def _history(returns, start_balance=1000.0, start_date="2024-01-01"):
    balances = start_balance * np.concatenate(([1.0], np.cumprod(1.0 + np.asarray(returns))))
    dates = pd.date_range(start_date, periods=len(balances), freq="D", tz="UTC")
    return pd.DataFrame({"date": dates, "total_quote": balances})


GAINING = [0.10, -0.02] * 20  # mean = (0.10 - 0.02) / 2 = +0.04
LOSING = [-0.10, 0.02] * 20  # mean = (-0.10 + 0.02) / 2 = -0.04


def test_returns_finite_float():
    result = calculate_sharpe_from_balance(_history(GAINING))

    assert isinstance(result, float)
    assert np.isfinite(result)


def test_positive_mean_return_gives_positive_sharpe():
    # mean = +0.04 and std is about 0.06, so mean / std > 0
    assert calculate_sharpe_from_balance(_history(GAINING)) > 0


def test_negative_mean_return_gives_negative_sharpe():
    # mean = -0.04 and std is about 0.06, so mean / std < 0
    assert calculate_sharpe_from_balance(_history(LOSING)) < 0


def test_higher_return_with_no_more_volatility_gives_higher_sharpe():
    # higher: mean = (0.10 + 0.02) / 2 = 0.06, half-spread = 0.04
    # lower:  mean = (0.06 - 0.02) / 2 = 0.02, half-spread = 0.04
    higher = calculate_sharpe_from_balance(_history([0.10, 0.02] * 20))
    lower = calculate_sharpe_from_balance(_history([0.06, -0.02] * 20))

    assert higher > lower


def test_independent_of_balance_scale():
    # (k * B[t]) / (k * B[t-1]) - 1 = B[t] / B[t-1] - 1
    small = calculate_sharpe_from_balance(_history(GAINING, start_balance=1.0))
    large = calculate_sharpe_from_balance(_history(GAINING, start_balance=1_000_000.0))

    assert large == pytest.approx(small, rel=1e-9)


def test_independent_of_calendar_offset():
    # Same returns and spacing, shifted by 52 * 7 = 364 days
    first = calculate_sharpe_from_balance(_history(GAINING, start_date="2023-01-02"))
    second = calculate_sharpe_from_balance(_history(GAINING, start_date="2024-01-01"))

    assert second == pytest.approx(first, rel=1e-9)


def test_custom_column_names():
    history = _history(GAINING)
    renamed = history.rename(columns={"date": "when", "total_quote": "equity"})

    result = calculate_sharpe_from_balance(renamed, date_col="when", balance_col="equity")

    assert result == pytest.approx(calculate_sharpe_from_balance(history), rel=1e-9)


def test_unrelated_columns_are_ignored():
    history = _history(GAINING)
    extended = history.assign(other=np.arange(len(history)))

    result = calculate_sharpe_from_balance(extended)

    assert result == pytest.approx(calculate_sharpe_from_balance(history), rel=1e-9)


def test_row_order_does_not_override_timestamps():
    history = _history(GAINING)
    reversed_rows = history.iloc[::-1].reset_index(drop=True)

    result = calculate_sharpe_from_balance(reversed_rows)

    assert result == pytest.approx(calculate_sharpe_from_balance(history), rel=1e-9)


# LOOKS WRONG: the request refers to a "documented equation" and cited definitions, but the docstring has neither; I would expect a formula or source, and without one these tests cannot show the value is correct.
# LOOKS WRONG: the request allows only pytest and numpy, but the signature requires a pd.DataFrame; pandas has to be imported to build the input, so I used it.
# NOT SETTLED: annualisation and sampling are unstated; are snapshots resampled (e.g. daily, and how are gaps or intraday rows handled), and what annualisation factor applies (365, 252, none)?
# NOT SETTLED: the ratio itself is undefined; are returns simple or logarithmic, what risk-free rate is subtracted, and is the standard deviation sample (ddof=1) or population (ddof=0)?
