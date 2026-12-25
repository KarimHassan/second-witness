import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_calmar_from_balance

# The documentation names the Calmar ratio but gives no formula, so no numeric
# value is asserted. The tests cover the return type and the column parameters.


def _history(balances, date_col="date", balance_col="total_quote"):
    return pd.DataFrame(
        {
            date_col: pd.date_range("2024-01-01", periods=len(balances), freq="D", tz="UTC"),
            balance_col: np.array(balances, dtype=float),
        }
    )


BALANCES = [1000.0, 1100.0, 990.0, 1050.0, 1200.0, 1140.0, 1300.0]
OTHER_BALANCES = [1000.0, 900.0, 950.0, 800.0, 850.0, 700.0, 750.0]


def test_returns_float():
    result = calculate_calmar_from_balance(_history(BALANCES))

    # Documented return type is float.
    assert isinstance(result, float)


def test_explicit_default_column_names_match_omitted_arguments():
    history = _history(BALANCES)

    implicit = calculate_calmar_from_balance(history)
    explicit = calculate_calmar_from_balance(history, date_col="date", balance_col="total_quote")

    # Documented defaults are "date" and "total_quote", so both calls are the same.
    assert explicit == pytest.approx(implicit)


def test_custom_column_names_give_same_result_as_default_names():
    expected = calculate_calmar_from_balance(_history(BALANCES))
    renamed = _history(BALANCES, date_col="snapshot_time", balance_col="equity")

    result = calculate_calmar_from_balance(renamed, date_col="snapshot_time", balance_col="equity")

    # Same timestamps and balances under other names: same ratio.
    assert result == pytest.approx(expected)


def test_selected_balance_column_is_used_instead_of_default_column():
    expected = calculate_calmar_from_balance(_history(BALANCES))
    history = _history(BALANCES, balance_col="equity")
    history["total_quote"] = OTHER_BALANCES

    result = calculate_calmar_from_balance(history, balance_col="equity")

    # Only "equity" (= BALANCES) is selected, so the other column has no effect.
    assert result == pytest.approx(expected)


def test_selected_date_column_is_used_instead_of_default_column():
    expected = calculate_calmar_from_balance(_history(BALANCES))
    history = _history(BALANCES, date_col="snapshot_time")
    history["date"] = pd.date_range("2000-01-01", periods=len(BALANCES), freq="365D", tz="UTC")

    result = calculate_calmar_from_balance(history, date_col="snapshot_time")

    # Only "snapshot_time" (daily dates) is selected, so "date" has no effect.
    assert result == pytest.approx(expected)


# NOT SETTLED: the Calmar formula is not given; how are return (total, mean daily or compounded), annualisation (days per year) and maximum drawdown (relative or absolute) calculated, and what scaling is applied?
# NOT SETTLED: balance snapshots can change through deposits or withdrawals; should these count as return and drawdown, or be removed first?
