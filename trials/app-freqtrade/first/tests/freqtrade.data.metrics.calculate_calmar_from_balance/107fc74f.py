# pandas is imported only because the function's signature requires a DataFrame.
# The documentation gives no equation, so these tests check only properties of a
# return / maximum-drawdown ratio. They do not verify the numerical value of the result.
import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_calmar_from_balance


def _history(balances, date_col="date", balance_col="total_quote"):
    return pd.DataFrame(
        {
            date_col: pd.date_range("2024-01-01", periods=len(balances), freq="D", tz="UTC"),
            balance_col: np.array(balances, dtype=float),
        }
    )


def test_returns_finite_float_for_gain_with_drawdown():
    result = calculate_calmar_from_balance(_history([100, 90, 120]))

    assert isinstance(result, float)
    assert np.isfinite(result)


def test_net_gain_with_drawdown_is_positive():
    # Total return = 120 / 100 - 1 = +0.20; max drawdown = (100 - 90) / 100 = 0.10
    assert calculate_calmar_from_balance(_history([100, 90, 120])) > 0


def test_net_loss_is_negative():
    # Total return = 80 / 100 - 1 = -0.20; max drawdown = (110 - 80) / 110 = 3/11
    assert calculate_calmar_from_balance(_history([100, 110, 80])) < 0


@pytest.mark.parametrize("scale", [0.001, 7.0, 10_000.0])
def test_independent_of_balance_units(scale):
    balances = np.array([100, 110, 95, 105, 130], dtype=float)

    # Returns and drawdowns are quotients of balances, so the scale cancels.
    expected = calculate_calmar_from_balance(_history(balances))
    result = calculate_calmar_from_balance(_history(balances * scale))

    assert result == pytest.approx(expected)


def test_custom_column_names_match_default_names():
    balances = [100, 110, 95, 105, 130]

    expected = calculate_calmar_from_balance(_history(balances))
    result = calculate_calmar_from_balance(
        _history(balances, date_col="when", balance_col="equity"),
        date_col="when",
        balance_col="equity",
    )

    assert result == pytest.approx(expected)


def test_higher_final_balance_with_same_drawdown_gives_higher_ratio():
    # Both max drawdowns = 0.10; total returns are +0.20 and +0.50
    lower = calculate_calmar_from_balance(_history([100, 90, 120]))
    higher = calculate_calmar_from_balance(_history([100, 90, 150]))

    assert higher > lower


def test_deeper_drawdown_with_same_endpoints_gives_lower_ratio():
    # Both total returns = +0.20; max drawdowns are 0.10 and 0.50
    shallow = calculate_calmar_from_balance(_history([100, 90, 120]))
    deep = calculate_calmar_from_balance(_history([100, 50, 120]))

    assert deep < shallow


# LOOKS WRONG: the request refers to a documented equation and cited definitions, but the docstring has neither; I would expect a stated formula, and without one passing tests are not evidence that the computed value is correct.

# NOT SETTLED: the return and annualisation are undefined; is the numerator CAGR, mean daily return or linearly scaled total return, over 365 or 252 days, as a fraction or percent, and with any square-root factor?
# NOT SETTLED: the sampling of snapshots is undefined; should several per day be resampled before computing returns and drawdown, and how should deposits or withdrawals be treated?
