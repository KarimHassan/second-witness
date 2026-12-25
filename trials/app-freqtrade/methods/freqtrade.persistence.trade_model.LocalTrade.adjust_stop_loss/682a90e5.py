from datetime import datetime, timezone

import numpy as np
import pytest

from freqtrade.persistence.trade_model import LocalTrade


def make_trade(is_short=False):
    return LocalTrade(
        pair="ETH/USDT",
        exchange="binance",
        open_rate=100.0,
        amount=1.0,
        stake_amount=100.0,
        fee_open=0.0,
        fee_close=0.0,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_short=is_short,
        leverage=1.0,
    )


@pytest.mark.parametrize(
    "price, stoploss, expected",
    [
        (100.0, -0.05, 95.0),  # 100 * (1 - 0.05) = 95
        (200.0, -0.10, 180.0),  # 200 * (1 - 0.10) = 180
        (50.0, -0.20, 40.0),  # 50 * (1 - 0.20) = 40
    ],
)
def test_initial_sets_stop_below_current_price_for_long(price, stoploss, expected):
    trade = make_trade()
    trade.adjust_stop_loss(price, stoploss, initial=True)
    assert trade.stop_loss == pytest.approx(expected)


def test_initial_sets_stop_above_current_price_for_short():
    trade = make_trade(is_short=True)
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    # short stop is on the losing side: 100 * (1 + 0.05) = 105
    assert trade.stop_loss == pytest.approx(105.0)


def test_numpy_float_price():
    trade = make_trade()
    trade.adjust_stop_loss(np.float64(100.0), -0.05, initial=True)
    assert trade.stop_loss == pytest.approx(95.0)  # 100 * 0.95 = 95


@pytest.mark.parametrize("new_price", [50.0, 150.0])
def test_initial_skips_when_stop_already_set_long(new_price):
    trade = make_trade()
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(new_price, -0.10, initial=True)
    assert trade.stop_loss == pytest.approx(95.0)  # unchanged: 100 * 0.95 = 95


@pytest.mark.parametrize("new_price", [50.0, 150.0])
def test_initial_skips_when_stop_already_set_short(new_price):
    trade = make_trade(is_short=True)
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(new_price, -0.10, initial=True)
    assert trade.stop_loss == pytest.approx(105.0)  # unchanged: 100 * 1.05 = 105


def test_long_stop_follows_rising_price():
    trade = make_trade()
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(120.0, -0.05)
    assert trade.stop_loss == pytest.approx(114.0)  # 120 * 0.95 = 114


def test_long_stop_does_not_loosen_without_refresh():
    trade = make_trade()
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(98.0, -0.05)
    # candidate 98 * 0.95 = 93.1 is looser than 100 * 0.95 = 95
    assert trade.stop_loss == pytest.approx(95.0)


def test_long_stop_loosens_with_refresh():
    trade = make_trade()
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(100.0, -0.10, allow_refresh=True)
    assert trade.stop_loss == pytest.approx(90.0)  # 100 * 0.90 = 90


def test_long_stop_tightens_with_refresh():
    trade = make_trade()
    trade.adjust_stop_loss(100.0, -0.10, initial=True)
    trade.adjust_stop_loss(100.0, -0.05, allow_refresh=True)
    assert trade.stop_loss == pytest.approx(95.0)  # 100 * 0.95 = 95


def test_short_stop_follows_falling_price():
    trade = make_trade(is_short=True)
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(80.0, -0.05)
    assert trade.stop_loss == pytest.approx(84.0)  # 80 * 1.05 = 84


def test_short_stop_does_not_loosen_without_refresh():
    trade = make_trade(is_short=True)
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(102.0, -0.05)
    # candidate 102 * 1.05 = 107.1 is looser than 100 * 1.05 = 105
    assert trade.stop_loss == pytest.approx(105.0)


def test_short_stop_loosens_with_refresh():
    trade = make_trade(is_short=True)
    trade.adjust_stop_loss(100.0, -0.05, initial=True)
    trade.adjust_stop_loss(100.0, -0.10, allow_refresh=True)
    assert trade.stop_loss == pytest.approx(110.0)  # 100 * 1.10 = 110


# LOOKS WRONG: "stoploss -0.05 -> -5% below current price", I would expect "5% below for longs, 5% above for shorts", because "-5% below" is a double negative and a short's stop sits above the price.
# LOOKS WRONG: the documentation describes a parameter "refresh", I would expect "allow_refresh", because that is the name in the signature.

# NOT SETTLED: leverage above 1: is stoploss a fraction of the price, or a fraction of the stake that must be divided by leverage to get the price distance?
