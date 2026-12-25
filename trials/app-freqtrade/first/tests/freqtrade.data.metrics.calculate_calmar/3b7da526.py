# No equation or cited definition was supplied, only "calculate calmar". These tests
# therefore check properties of a return / maximum-drawdown ratio, NOT its magnitude.
# Passing them is not evidence that the returned number is correct.
# pandas is imported only because the signature requires a DataFrame.
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_calmar

START = datetime(2023, 1, 1, tzinfo=timezone.utc)
END = START + timedelta(days=365)
BALANCE = 1000.0


def make_trades(profits):
    return pd.DataFrame(
        {
            "close_date": [START + timedelta(days=30 * (i + 1)) for i in range(len(profits))],
            "profit_abs": np.array(profits, dtype=float),
        }
    )


def calmar(profits, max_date=END, balance=BALANCE):
    return calculate_calmar(make_trades(profits), START, max_date, balance)


def test_net_profit_with_drawdown_is_positive_and_finite():
    # net = 100 - 50 + 30 = +80 > 0; drawdown = 50 > 0, so return / drawdown > 0
    result = calmar([100, -50, 30])
    assert np.isfinite(result)
    assert result > 0


def test_net_loss_is_negative_and_finite():
    # net = 50 - 150 + 20 = -80 < 0; drawdown = 150 > 0, so return / drawdown < 0
    result = calmar([50, -150, 20])
    assert np.isfinite(result)
    assert result < 0


def test_break_even_with_drawdown_is_zero():
    # net = 100 - 150 + 50 = 0, so return = 0; drawdown = 150, so 0 / drawdown = 0
    assert calmar([100, -150, 50]) == pytest.approx(0.0, abs=1e-12)


def test_deeper_drawdown_lowers_ratio_for_same_profit():
    # both net +80; drawdowns from the same peak of 1100 are 50 and 90
    assert calmar([100, -50, 30]) > calmar([100, -90, 70]) > 0


def test_longer_period_lowers_ratio_for_same_profit():
    # same +80 and same drawdown, earned over 365 days vs 730 days
    one_year = calmar([100, -50, 30])
    two_years = calmar([100, -50, 30], max_date=START + timedelta(days=730))
    assert one_year > two_years > 0


@pytest.mark.parametrize("scale", [0.01, 10.0, 1000.0])
def test_independent_of_currency_scale(scale):
    # (k * profit) / (k * balance) = profit / balance, for both return and drawdown
    base = calmar([100, -50, 30])
    scaled = calmar([100 * scale, -50 * scale, 30 * scale], balance=BALANCE * scale)
    assert scaled == pytest.approx(base, rel=1e-9)


def test_row_order_does_not_matter():
    # drawdown follows close_date order, not the order of the DataFrame rows
    trades = make_trades([100, -50, 30, -40, 60])
    shuffled = trades.iloc[[3, 0, 4, 2, 1]].reset_index(drop=True)
    expected = calculate_calmar(trades, START, END, BALANCE)
    result = calculate_calmar(shuffled, START, END, BALANCE)
    assert result == pytest.approx(expected, rel=1e-9)


# NOT SETTLED: the return term and scaling are undefined; is it compound annual growth (as in Young's 1991 Calmar, over 36 months) or a mean daily return, in percent or as a fraction, and with what annualisation factor?
# NOT SETTLED: the drawdown denominator is undefined; is it the largest fall relative to the running equity peak (including the starting balance), or an absolute fall divided by the starting balance?
