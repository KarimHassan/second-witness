import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from freqtrade.enums import SignalDirection
from freqtrade.freqtradebot import FreqtradeBot


PAIR = "ETH/USDT"


def make_bot(signal, tag=None, entry_result=True):
    # A stand-in for `self`: no exchange, database or network is touched.
    bot = MagicMock()
    bot.config = {
        "max_open_trades": 3,
        "stake_currency": "USDT",
        "stake_amount": 100.0,
        "entry_pricing": {"check_depth_of_market": {"enabled": False}},
    }
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC"),
            "close": np.array([100.0, 101.0, 102.0]),
        }
    )
    bot.dataprovider.get_analyzed_dataframe.return_value = (frame, frame["date"].iloc[-1])
    bot.strategy.timeframe = "5m"
    bot.strategy.get_entry_signal.return_value = (signal, tag)
    bot.strategy.is_pair_locked.return_value = False
    bot.get_free_open_trades.return_value = 3
    bot.wallets.get_trade_stake_amount.return_value = 100.0
    bot.execute_entry.return_value = entry_result
    return bot


def entry_pair(call):
    return call.args[0] if call.args else call.kwargs["pair"]


def test_no_entry_signal_returns_false_and_issues_no_order():
    bot = make_bot(signal=None)

    result = FreqtradeBot.create_trade(bot, PAIR)

    # No signal -> no trade created -> False
    assert result is False
    # No signal -> 0 entry orders
    assert bot.execute_entry.call_count == 0


@pytest.mark.parametrize("signal", [SignalDirection.LONG, SignalDirection.SHORT])
def test_entry_signal_creates_trade_and_returns_true(signal):
    bot = make_bot(signal=signal, tag="my_tag")

    result = FreqtradeBot.create_trade(bot, PAIR)

    # Signal present and entry succeeds -> trade created -> True
    assert result is True
    # One signal for one pair -> 1 entry order
    assert bot.execute_entry.call_count == 1
    # The order is for the pair that was checked
    assert entry_pair(bot.execute_entry.call_args) == PAIR


@pytest.mark.parametrize(
    "signal, expected_short",
    [
        (SignalDirection.LONG, False),  # long signal -> not short
        (SignalDirection.SHORT, True),  # short signal -> short
    ],
)
def test_entry_order_follows_signal_direction(signal, expected_short):
    bot = make_bot(signal=signal)

    FreqtradeBot.create_trade(bot, PAIR)

    assert bot.execute_entry.call_count == 1
    # execute_entry defaults to is_short=False when the argument is omitted
    assert bot.execute_entry.call_args.kwargs.get("is_short", False) is expected_short


def test_signal_is_checked_for_requested_pair():
    bot = make_bot(signal=None)

    FreqtradeBot.create_trade(bot, "BTC/USDT")

    call = bot.strategy.get_entry_signal.call_args
    checked_pair = call.args[0] if call.args else call.kwargs["pair"]
    # Requested pair is BTC/USDT, so that pair's signal is checked
    assert checked_pair == "BTC/USDT"


def test_failed_entry_returns_false():
    bot = make_bot(signal=SignalDirection.LONG, entry_result=False)

    result = FreqtradeBot.create_trade(bot, PAIR)

    # Entry not executed -> no trade created -> False
    assert result is False


# NOT SETTLED: The documentation says an entry signal creates a trade, without mentioning pair locks or free trade slots; should either one block creation and return False?
# NOT SETTLED: The stake for the new entry order is not defined; which source or calculation should determine it?
