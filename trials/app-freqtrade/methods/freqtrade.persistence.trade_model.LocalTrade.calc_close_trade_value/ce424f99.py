from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(**overrides):
    params = {
        "pair": "ETH/USDT",
        "base_currency": "ETH",
        "stake_currency": "USDT",
        "exchange": "binance",
        "open_rate": 100.0,
        "amount": 2.0,
        "stake_amount": 200.0,
        "fee_open": 0.001,
        "fee_close": 0.002,
        "open_date": datetime.now(tz=timezone.utc) - timedelta(hours=10),
        "is_open": True,
        "is_short": False,
        "leverage": 1.0,
        "interest_rate": 0.0,
        "trading_mode": TradingMode.SPOT,
    }
    params.update(overrides)
    return LocalTrade(**params)


def test_spot_long_deducts_close_fee():
    trade = make_trade()
    # 2 * 110 = 220; fee 220 * 0.002 = 0.44; 220 - 0.44 = 219.56
    assert trade.calc_close_trade_value(110.0) == pytest.approx(219.56, rel=1e-9)


def test_spot_long_losing_rate():
    trade = make_trade()
    # 2 * 80 = 160; 160 * (1 - 0.002) = 159.68
    assert trade.calc_close_trade_value(80.0) == pytest.approx(159.68, rel=1e-9)


def test_zero_close_fee_gives_gross_value():
    trade = make_trade(fee_close=0.0)
    # 2 * 110 = 220
    assert trade.calc_close_trade_value(110.0) == pytest.approx(220.0, rel=1e-9)


def test_uses_close_fee_not_open_fee():
    trade = make_trade(fee_open=0.05, fee_close=0.01)
    # 2 * 110 * (1 - 0.01) = 217.8
    assert trade.calc_close_trade_value(110.0) == pytest.approx(217.8, rel=1e-9)


def test_explicit_amount_overrides_trade_amount():
    trade = make_trade()
    # 0.5 * 110 = 55; 55 * (1 - 0.002) = 54.89
    assert trade.calc_close_trade_value(110.0, amount=0.5) == pytest.approx(54.89, rel=1e-9)


def test_amount_none_uses_trade_amount():
    trade = make_trade(amount=3.0)
    # 3 * 110 * (1 - 0.002) = 329.34
    assert trade.calc_close_trade_value(110.0, amount=None) == pytest.approx(329.34, rel=1e-9)


def test_value_does_not_depend_on_open_rate():
    low = make_trade(open_rate=50.0)
    high = make_trade(open_rate=150.0)
    # both: 2 * 110 * (1 - 0.002) = 219.56
    assert low.calc_close_trade_value(110.0) == pytest.approx(219.56, rel=1e-9)
    assert high.calc_close_trade_value(110.0) == pytest.approx(219.56, rel=1e-9)


@pytest.mark.parametrize(
    "rate, expected",
    [
        (0.5, 0.998),  # 2 * 0.5 * 0.998 = 0.998
        (100.0, 199.6),  # 2 * 100 * 0.998 = 199.6
        (12345.678, 24641.973288),  # 24691.356 * 0.998 = 24641.973288
    ],
)
def test_spot_long_several_rates(rate, expected):
    trade = make_trade()
    assert np.isclose(trade.calc_close_trade_value(rate), expected, rtol=1e-9, atol=0)


def test_futures_long_without_funding_fees():
    trade = make_trade(trading_mode=TradingMode.FUTURES, leverage=3.0, funding_fees=0.0)
    # amount is the whole position: 2 * 110 * (1 - 0.002) = 219.56
    assert trade.calc_close_trade_value(110.0) == pytest.approx(219.56, rel=1e-9)


def test_futures_short_adds_close_fee_to_buyback_cost():
    trade = make_trade(
        trading_mode=TradingMode.FUTURES, is_short=True, leverage=3.0, funding_fees=0.0
    )
    # buy back: 2 * 90 = 180; fee 180 * 0.002 = 0.36; 180 + 0.36 = 180.36
    assert trade.calc_close_trade_value(90.0) == pytest.approx(180.36, rel=1e-9)


def test_margin_long_with_zero_interest():
    trade = make_trade(trading_mode=TradingMode.MARGIN, leverage=3.0, interest_rate=0.0)
    # no interest: 2 * 110 * (1 - 0.002) = 219.56
    assert trade.calc_close_trade_value(110.0) == pytest.approx(219.56, rel=1e-9)


def test_margin_short_with_zero_interest():
    trade = make_trade(
        trading_mode=TradingMode.MARGIN, is_short=True, leverage=3.0, interest_rate=0.0
    )
    # no interest: 2 * 90 * (1 + 0.002) = 180.36
    assert trade.calc_close_trade_value(90.0) == pytest.approx(180.36, rel=1e-9)


def test_does_not_close_or_modify_trade():
    trade = make_trade()
    trade.calc_close_trade_value(110.0, amount=1.0)
    assert trade.is_open is True
    assert trade.amount == 2.0
    assert trade.close_rate is None


# LOOKS WRONG: the return is described as "value in stake currency of the open trade"; I would expect the value of closing the trade at `rate`, because the summary says "close value" and the method is calc_close_trade_value.
# NOT SETTLED: "including fees" does not say whether funding_fees count in futures mode or with which sign; is a positive funding_fees money received or paid by the trade, for longs and for shorts?
# NOT SETTLED: the documentation does not say whether margin interest is part of the close value; should it be deducted from a long's proceeds and added to a short's buy-back cost, and is the short's close fee charged on the interest too?
