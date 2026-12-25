import pandas as pd
import pytest

from freqtrade.strategy.interface import IStrategy


class _Strategy(IStrategy):
    timeframe = "5m"
    stoploss = -0.1
    minimal_roi = {"0": 0.1}

    def populate_indicators(self, dataframe, metadata):
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        return dataframe


@pytest.fixture
def strategy():
    return _Strategy({"stake_currency": "USDT", "timeframe": "5m"})


def _frame(rows):
    """Build ascending 5m candles; the last one has just closed."""
    end = pd.Timestamp.now(tz="UTC").floor("5min") - pd.Timedelta(minutes=5)
    df = pd.DataFrame(rows)
    df["date"] = pd.date_range(end=end, periods=len(rows), freq="5min")
    return df


def _row(enter_long=0, exit_long=0, enter_short=0, exit_short=0):
    return {
        "open": 1.0,
        "high": 1.1,
        "low": 0.9,
        "close": 1.0,
        "volume": 100.0,
        "enter_long": enter_long,
        "exit_long": exit_long,
        "enter_short": enter_short,
        "exit_short": exit_short,
    }


def _signal(strategy, df, is_short):
    return strategy.get_exit_signal("ANT/BTC", "5m", df, is_short=is_short)


@pytest.mark.parametrize("enter", [0, 1])
@pytest.mark.parametrize("exit_", [0, 1])
def test_long_reads_long_columns(strategy, enter, exit_):
    # Short columns hold the opposite values, so reading them would fail.
    df = _frame([_row(enter, exit_, 1 - enter, 1 - exit_)])
    result = _signal(strategy, df, False)
    # is_short=False: (enter_long, exit_long)
    assert result[:2] == (bool(enter), bool(exit_))


@pytest.mark.parametrize("enter", [0, 1])
@pytest.mark.parametrize("exit_", [0, 1])
def test_short_reads_short_columns(strategy, enter, exit_):
    # Long columns hold the opposite values, so reading them would fail.
    df = _frame([_row(1 - enter, 1 - exit_, enter, exit_)])
    result = _signal(strategy, df, True)
    # is_short=True: (enter_short, exit_short)
    assert result[:2] == (bool(enter), bool(exit_))


def test_long_uses_latest_candle_when_signal_is_set_only_there(strategy):
    df = _frame([_row(), _row(), _row(exit_long=1)])
    # last row: enter_long=0, exit_long=1
    assert _signal(strategy, df, False)[:2] == (False, True)


def test_long_ignores_signals_on_older_candles(strategy):
    df = _frame([_row(enter_long=1, exit_long=1), _row(exit_long=1), _row()])
    # current signal is the last row: enter_long=0, exit_long=0
    assert _signal(strategy, df, False)[:2] == (False, False)


def test_short_uses_latest_candle(strategy):
    df = _frame([_row(exit_short=1), _row(enter_short=1)])
    # last row: enter_short=1, exit_short=0
    assert _signal(strategy, df, True)[:2] == (True, False)


def test_result_has_annotated_shape(strategy):
    df = _frame([_row(exit_long=1)])
    result = _signal(strategy, df, False)
    # annotation: tuple[bool, bool, str | None], so 3 elements
    assert isinstance(result, tuple)
    assert len(result) == 3
    assert result[2] is None or isinstance(result[2], str)


# LOOKS WRONG: the return is documented as "(enter, exit) A bool-tuple", I would expect a three-item description, because the annotation is tuple[bool, bool, str | None].

# NOT SETTLED: the third return value is never described; which column or source supplies it, and what is it when there is no tag?
# NOT SETTLED: is_short defaults to None; should None read the long columns, or mean there is no trade direction and so give no signal?
