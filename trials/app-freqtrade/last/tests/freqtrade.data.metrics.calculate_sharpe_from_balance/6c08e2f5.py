import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sharpe_from_balance


def _frame(balances, date_col="date", balance_col="total_quote"):
    return pd.DataFrame(
        {
            date_col: pd.date_range("2024-01-01", periods=len(balances), freq="D", tz="UTC"),
            balance_col: np.asarray(balances, dtype=float),
        }
    )


def _balances(returns, start=1000.0):
    # balance[n] = start * product of (1 + r) over the first n returns
    return start * np.cumprod(np.concatenate(([1.0], 1.0 + np.asarray(returns))))


GAINS = [0.10, 0.05] * 15
LOSSES = [-0.10, -0.05] * 15
MIXED = [0.04, -0.02, 0.03, -0.01, 0.05, -0.03] * 5


def test_returns_finite_float():
    result = calculate_sharpe_from_balance(_frame(_balances(MIXED)))
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_consistent_large_gains_give_positive_sharpe():
    # every return is +5% or +10%, so the mean return is (0.10 + 0.05) / 2 = +0.075
    # and the standard deviation is positive, giving a positive ratio
    assert calculate_sharpe_from_balance(_frame(_balances(GAINS))) > 0


def test_consistent_large_losses_give_negative_sharpe():
    # every return is -5% or -10%, so the mean return is (-0.10 - 0.05) / 2 = -0.075
    # and the standard deviation is positive, giving a negative ratio
    assert calculate_sharpe_from_balance(_frame(_balances(LOSSES))) < 0


def test_result_does_not_depend_on_balance_scale():
    # multiplying every balance by 1000 leaves each return unchanged:
    # (1000 * b1) / (1000 * b0) = b1 / b0
    small = calculate_sharpe_from_balance(_frame(_balances(MIXED, start=10.0)))
    large = calculate_sharpe_from_balance(_frame(_balances(MIXED, start=10_000.0)))
    assert large == pytest.approx(small)


def test_custom_column_names_match_default_names():
    balances = _balances(MIXED)
    default = calculate_sharpe_from_balance(_frame(balances))
    custom = calculate_sharpe_from_balance(
        _frame(balances, date_col="timestamp", balance_col="equity"),
        date_col="timestamp",
        balance_col="equity",
    )
    assert custom == pytest.approx(default)


def test_selected_balance_column_is_used():
    frame = _frame(_balances(GAINS), balance_col="equity")
    frame["total_quote"] = _balances(LOSSES)

    # "equity" only rises, while the default "total_quote" only falls
    assert calculate_sharpe_from_balance(frame, balance_col="equity") > 0
    assert calculate_sharpe_from_balance(frame) < 0


# NOT SETTLED: the Sharpe formula is not given, so which return period, annualisation factor, risk-free rate and standard deviation estimator should be used?
# NOT SETTLED: balance snapshots may be irregular, several per day, or include deposits and withdrawals, so how should they be resampled and should external cash flows be excluded from returns?
