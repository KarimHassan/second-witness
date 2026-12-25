from datetime import datetime, timezone

import numpy as np
import pytest

from freqtrade.enums import TradingMode
from freqtrade.persistence.trade_model import LocalTrade


def make_trade(is_short, stop_loss):
    trade = LocalTrade(
        exchange="binance",
        pair="ETH/USDT:USDT",
        open_rate=100.0,
        amount=1.0,
        stake_amount=20.0,
        leverage=5.0,
        is_short=is_short,
        trading_mode=TradingMode.FUTURES,
        fee_open=0.001,
        fee_close=0.001,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    trade.stop_loss = stop_loss
    trade.initial_stop_loss = stop_loss
    return trade


@pytest.mark.parametrize(
    "is_short, stop_loss, liquidation_price",
    [
        (False, 90.0, 81.0),  # long: 100 * (1 - 0.19) = 81
        (True, 110.0, 119.0),  # short: 100 * (1 + 0.19) = 119
    ],
)
def test_sets_liquidation_price(is_short, stop_loss, liquidation_price):
    trade = make_trade(is_short, stop_loss)

    trade.set_liquidation_price(liquidation_price)

    assert np.isclose(trade.liquidation_price, liquidation_price)


@pytest.mark.parametrize(
    "is_short, stop_loss, liquidation_price",
    [
        (False, 90.0, 81.0),  # long: stop 90 > liquidation 81, so it is not past it
        (True, 110.0, 119.0),  # short: stop 110 < liquidation 119, so it is not past it
    ],
)
def test_safe_stop_loss_is_unchanged(is_short, stop_loss, liquidation_price):
    trade = make_trade(is_short, stop_loss)

    trade.set_liquidation_price(liquidation_price)

    assert np.isclose(trade.stop_loss, stop_loss)  # already valid: stays at 90 or 110


def test_long_stop_loss_not_below_liquidation_price():
    trade = make_trade(is_short=False, stop_loss=70.0)

    trade.set_liquidation_price(81.0)

    assert trade.stop_loss >= 81.0  # long: 70 < 81 is past liquidation, so it must be >= 81


def test_short_stop_loss_not_above_liquidation_price():
    trade = make_trade(is_short=True, stop_loss=130.0)

    trade.set_liquidation_price(119.0)

    assert trade.stop_loss <= 119.0  # short: 130 > 119 is past liquidation, so it must be <= 119


@pytest.mark.parametrize(
    "is_short, stop_loss, first_price, second_price",
    [
        (False, 90.0, 81.0, 85.0),  # long: 90 stays above both 81 and 85
        (True, 110.0, 119.0, 115.0),  # short: 110 stays below both 119 and 115
    ],
)
def test_liquidation_price_can_be_updated(is_short, stop_loss, first_price, second_price):
    trade = make_trade(is_short, stop_loss)

    trade.set_liquidation_price(first_price)
    trade.set_liquidation_price(second_price)

    assert np.isclose(trade.liquidation_price, second_price)  # latest value: 85 or 115
    assert np.isclose(trade.stop_loss, stop_loss)  # never past liquidation: stays 90 or 110


# LOOKS WRONG: the method is said to assure stop_loss is not past liquidation, but a separate stoploss_or_liquidation property exists; I expect stop_loss itself to be constrained as stated, so if only that property does it, the docstring is inaccurate.
