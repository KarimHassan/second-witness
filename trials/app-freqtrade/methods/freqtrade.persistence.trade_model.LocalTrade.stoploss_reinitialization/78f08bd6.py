import pytest
import numpy as np
from datetime import datetime, timezone

from freqtrade.persistence.trade_model import LocalTrade


@pytest.fixture(autouse=True)
def clean_trades():
    LocalTrade.reset_trades()
    yield
    LocalTrade.reset_trades()


def make_trade(pair="ETH/USDT", open_rate=100.0, stoploss=-0.10, is_short=False, is_open=True):
    trade = LocalTrade(
        id=1,
        pair=pair,
        exchange="binance",
        open_rate=open_rate,
        amount=1.0,
        stake_amount=open_rate,
        fee_open=0.001,
        fee_close=0.001,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_open=is_open,
        is_short=is_short,
        leverage=1.0,
    )
    trade.adjust_stop_loss(open_rate, stoploss, initial=True)
    LocalTrade.add_bt_trade(trade)
    return trade


def test_tighter_stoploss_applied_to_long():
    trade = make_trade(stoploss=-0.10)

    LocalTrade.stoploss_reinitialization(-0.05)

    # 100 * (1 - 0.05) = 95
    assert np.isclose(trade.initial_stop_loss, 95.0)
    # non-trailing trade: the active stop follows the initial stop, 95
    assert np.isclose(trade.stop_loss, 95.0)
    # magnitude of the desired ratio = 0.05
    assert np.isclose(abs(trade.initial_stop_loss_pct), 0.05)


def test_wider_stoploss_applied_to_long_initial_stop():
    trade = make_trade(stoploss=-0.10)

    LocalTrade.stoploss_reinitialization(-0.20)

    # 100 * (1 - 0.20) = 80
    assert np.isclose(trade.initial_stop_loss, 80.0)
    # magnitude of the desired ratio = 0.20
    assert np.isclose(abs(trade.initial_stop_loss_pct), 0.20)


def test_tighter_stoploss_applied_to_short():
    trade = make_trade(stoploss=-0.10, is_short=True)

    LocalTrade.stoploss_reinitialization(-0.05)

    # short stop is above entry: 100 * (1 + 0.05) = 105
    assert np.isclose(trade.initial_stop_loss, 105.0)
    # non-trailing trade: active stop = 105
    assert np.isclose(trade.stop_loss, 105.0)
    # magnitude of the desired ratio = 0.05
    assert np.isclose(abs(trade.initial_stop_loss_pct), 0.05)


def test_all_open_trades_are_adjusted():
    first = make_trade(pair="ETH/USDT", open_rate=100.0)
    second = make_trade(pair="BTC/USDT", open_rate=2000.0)
    third = make_trade(pair="ETH/USDT", open_rate=50.0)

    LocalTrade.stoploss_reinitialization(-0.04)

    # 100 * 0.96 = 96
    assert np.isclose(first.initial_stop_loss, 96.0)
    # 2000 * 0.96 = 1920
    assert np.isclose(second.initial_stop_loss, 1920.0)
    # 50 * 0.96 = 48
    assert np.isclose(third.initial_stop_loss, 48.0)


def test_closed_trade_is_not_adjusted():
    closed = make_trade(is_open=False, stoploss=-0.10)
    opened = make_trade(pair="BTC/USDT", stoploss=-0.10)

    LocalTrade.stoploss_reinitialization(-0.05)

    # closed trade keeps 100 * (1 - 0.10) = 90
    assert np.isclose(closed.initial_stop_loss, 90.0)
    assert np.isclose(closed.stop_loss, 90.0)
    # open trade moves to 100 * (1 - 0.05) = 95
    assert np.isclose(opened.initial_stop_loss, 95.0)


def test_same_stoploss_leaves_values_unchanged():
    trade = make_trade(stoploss=-0.10)

    LocalTrade.stoploss_reinitialization(-0.10)

    # 100 * (1 - 0.10) = 90
    assert np.isclose(trade.initial_stop_loss, 90.0)
    assert np.isclose(trade.stop_loss, 90.0)
    assert np.isclose(abs(trade.initial_stop_loss_pct), 0.10)


# NOT SETTLED: trades whose stop has already trailed, under "all open trades", could be reset or skipped; should their initial or active stop change?
# NOT SETTLED: with leverage above 1, desired_stoploss could be a price move or a loss on stake (price move divided by leverage); which is meant?
