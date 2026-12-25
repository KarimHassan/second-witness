# The docstring gives no equation and cites no source. Expected values use the conventional definitions:
#   W = winners / N, L = losers / N, AW = mean winning profit, AL = mean absolute loss
#   expectancy       = W * AW - L * AL
#   expectancy_ratio = (1 + AW / AL) * W - 1
# The ratio tests are only as strong as this assumed definition.
# Every case has both winners and losers and no break-even trades.
# pandas is imported only because the function requires a DataFrame as input.

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_expectancy


def make_trades(profits):
    profits = np.asarray(profits, dtype=float)
    return pd.DataFrame(
        {
            "close_date": pd.date_range("2024-01-01", periods=len(profits), freq="D", tz="UTC"),
            "profit_abs": profits,
        }
    )


CASES = [
    # profits, expectancy, expectancy_ratio
    # W=2/4, AW=15, L=2/4, AL=5: E=0.5*15-0.5*5=5; ratio=(1+15/5)*0.5-1=1
    ([10, -5, 20, -5], 5.0, 1.0),
    # W=1/5, AW=30, L=4/5, AL=15: E=0.2*30-0.8*15=-6; ratio=(1+30/15)*0.2-1=-0.4
    ([30, -10, -20, -10, -20], -6.0, -0.4),
    # W=3/4, AW=20, L=1/4, AL=60: E=0.75*20-0.25*60=0; ratio=(1+20/60)*0.75-1=0
    ([10, 20, 30, -60], 0.0, 0.0),
    # W=2/3, AW=2.5, L=1/3, AL=2: E=(2/3)*2.5-(1/3)*2=1; ratio=(1+2.5/2)*(2/3)-1=0.5
    ([3.5, 1.5, -2.0], 1.0, 0.5),
]


@pytest.mark.parametrize("profits, expected, _ratio", CASES)
def test_expectancy(profits, expected, _ratio):
    expectancy, _ = calculate_expectancy(make_trades(profits))
    assert expectancy == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("profits, _expectancy, expected", CASES)
def test_expectancy_ratio(profits, _expectancy, expected):
    _, ratio = calculate_expectancy(make_trades(profits))
    assert ratio == pytest.approx(expected, abs=1e-12)


def test_trade_order_does_not_change_result():
    # Same trades as [10, -5, 20, -5]: E=5, ratio=1
    result = calculate_expectancy(make_trades([-5, -5, 20, 10]))
    assert result == pytest.approx((5.0, 1.0))


def test_scaling_profits_scales_expectancy_but_not_ratio():
    # [10, -5, 20, -5] * 1000: E=5*1000=5000; ratio stays 1
    result = calculate_expectancy(make_trades([10000, -5000, 20000, -5000]))
    assert result == pytest.approx((5000.0, 1.0))


def test_repeating_trade_set_does_not_change_result():
    # Three copies keep W, L, AW and AL unchanged: E=5, ratio=1
    result = calculate_expectancy(make_trades([10, -5, 20, -5] * 3))
    assert result == pytest.approx((5.0, 1.0))


# LOOKS WRONG: the request refers to a documented equation and cited definitions, but the docstring has neither; I would expect both formulas to be stated, because these tests cannot confirm agreement with a documented method.

# NOT SETTLED: the definition of expectancy_ratio is not given; is it (1 + AW/AL) * W - 1, as assumed here, or another ratio?
# NOT SETTLED: break-even trades are not addressed; is the loss rate losers / N or 1 - W, and do zero-profit trades count in N?
