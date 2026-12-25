import pytest
import numpy as np

from freqtrade.data.metrics import calculate_sortino_from_balance

pd = pytest.importorskip("pandas")

# Scope: the documentation gives no equation, target return, downside-deviation
# definition or annualization factor, so no exact value is asserted.
# These tests check only relational and directional properties of a
# return-based Sortino ratio. Passing them does not show the number is correct.


def _balances(returns, start=1000.0):
    # balance_n = start * product(1 + r_i), one snapshot per consecutive day
    values = start * np.cumprod(np.concatenate(([1.0], 1.0 + np.array(returns))))
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D", tz="UTC")
    return pd.DataFrame({"date": dates, "total_quote": values})


# mean = (0.10 - 0.05 + 0.12 - 0.02) / 4 = +0.0375
GAINING = [0.10, -0.05, 0.12, -0.02] * 5
# mean = (-0.10 + 0.05 - 0.12 + 0.02) / 4 = -0.0375
LOSING = [-0.10, 0.05, -0.12, 0.02] * 5


def test_returns_finite_float():
    result = calculate_sortino_from_balance(_balances(GAINING))
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_positive_for_positive_mean_return():
    # mean return = +0.0375 per day, downside risk > 0, so ratio > 0
    assert calculate_sortino_from_balance(_balances(GAINING)) > 0


def test_negative_for_negative_mean_return():
    # mean return = -0.0375 per day, downside risk > 0, so ratio < 0
    assert calculate_sortino_from_balance(_balances(LOSING)) < 0


def test_independent_of_balance_scale():
    # (k * b_n) / (k * b_(n-1)) = b_n / b_(n-1), so returns are unchanged
    small = calculate_sortino_from_balance(_balances(GAINING, start=1.0))
    large = calculate_sortino_from_balance(_balances(GAINING, start=1_000_000.0))
    assert small == pytest.approx(large, rel=1e-8)


def test_larger_gains_with_same_losses_give_higher_ratio():
    # losses are -0.05 and -0.02 in both series
    # mean: (0.10 - 0.05 + 0.12 - 0.02) / 4 = 0.0375
    # mean: (0.20 - 0.05 + 0.22 - 0.02) / 4 = 0.0875
    better = [0.20, -0.05, 0.22, -0.02] * 5
    assert calculate_sortino_from_balance(_balances(better)) > (
        calculate_sortino_from_balance(_balances(GAINING))
    )


def test_custom_column_names():
    default = _balances(GAINING)
    renamed = default.rename(columns={"date": "when", "total_quote": "equity"})
    expected = calculate_sortino_from_balance(default)  # same data, same value
    result = calculate_sortino_from_balance(renamed, date_col="when", balance_col="equity")
    assert result == pytest.approx(expected)


def test_unrelated_columns_are_ignored():
    plain = _balances(GAINING)
    extra = plain.assign(other=np.arange(len(plain)))
    expected = calculate_sortino_from_balance(plain)  # balances are identical
    assert calculate_sortino_from_balance(extra) == pytest.approx(expected)


# LOOKS WRONG: the request refers to a documented equation and cited definitions, but the docstring has neither; I would expect both, since without them exact correctness cannot be tested.

# NOT SETTLED: the Sortino formula is unstated; what are the target or risk-free return, the downside-deviation definition (RMS over all periods or std of losses only) and the annualization factor?
# NOT SETTLED: the return series is undefined; are returns simple or log, taken per snapshot or resampled (e.g. daily), and how should deposits or withdrawals be treated?
