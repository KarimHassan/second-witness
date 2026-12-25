from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from freqtrade.strategy.interface import IStrategy


class _DefaultStrategy(IStrategy):
    """Supplies the populate methods only; custom_sell is inherited unchanged."""

    def populate_indicators(self, dataframe, metadata):
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        return dataframe


NOW = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def strategy():
    return _DefaultStrategy({"stake_currency": "USDT"})


def _trade(is_short=False, open_rate=100.0):
    trade = MagicMock()
    trade.pair = "BTC/USDT"
    trade.is_short = is_short
    trade.open_rate = open_rate
    trade.open_date_utc = NOW - timedelta(hours=5)
    return trade


def _call(strategy, trade, current_rate, current_profit, **kwargs):
    return strategy.custom_sell(
        pair="BTC/USDT",
        trade=trade,
        current_time=NOW,
        current_rate=current_rate,
        current_profit=current_profit,
        **kwargs,
    )


@pytest.mark.parametrize(
    "current_rate,current_profit",
    [
        (150.0, 0.5),  # (150 - 100) / 100 = 0.5; no override, so no exit: None or False
        (100.0, 0.0),  # (100 - 100) / 100 = 0.0; no override, so no exit: None or False
        (50.0, -0.5),  # (50 - 100) / 100 = -0.5; no override, so no exit: None or False
    ],
)
def test_default_long_trade_gives_no_exit_signal(strategy, current_rate, current_profit):
    result = _call(strategy, _trade(), current_rate, current_profit)

    assert result is None or result is False


@pytest.mark.parametrize(
    "current_rate,current_profit",
    [
        (50.0, 0.5),  # short: (100 - 50) / 100 = 0.5; no override: None or False
        (150.0, -0.5),  # short: (100 - 150) / 100 = -0.5; no override: None or False
    ],
)
def test_default_short_trade_gives_no_exit_signal(strategy, current_rate, current_profit):
    result = _call(strategy, _trade(is_short=True), current_rate, current_profit)

    assert result is None or result is False


def test_default_accepts_additional_keyword_arguments(strategy):
    # Extra keyword arguments do not create an exit signal: None or False
    result = _call(strategy, _trade(), 110.0, 0.1, future_argument="value")

    assert result is None or result is False


def test_default_gives_no_exit_signal_for_numpy_inputs(strategy):
    # (110 - 100) / 100 = 0.1; no override: None or False
    result = _call(strategy, _trade(), np.float64(110.0), np.float64(0.1))

    assert result is None or result is False


# NOT SETTLED: custom_sell is deprecated in favour of custom_exit; should a strategy that overrides only custom_sell still have its result returned by custom_exit?
