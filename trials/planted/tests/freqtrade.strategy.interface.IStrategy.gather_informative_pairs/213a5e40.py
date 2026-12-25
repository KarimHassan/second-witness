import pytest

from freqtrade.enums import CandleType, TradingMode
from freqtrade.strategy import informative
from freqtrade.strategy.interface import IStrategy


WHITELIST = ["ETH/USDT", "XRP/USDT"]


class FakeDataProvider:
    def current_whitelist(self):
        return list(WHITELIST)


class BaseStrategy(IStrategy):
    timeframe = "5m"
    stoploss = -0.1
    minimal_roi = {"0": 0.1}
    user_pairs = []

    def informative_pairs(self):
        return list(self.user_pairs)

    def populate_indicators(self, dataframe, metadata):
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        return dataframe


def make(cls, user_pairs=()):
    config = {
        "stake_currency": "USDT",
        "trading_mode": TradingMode.SPOT,
        "candle_type_def": CandleType.SPOT,
    }
    strategy = cls(config)
    strategy.user_pairs = list(user_pairs)
    strategy.dp = FakeDataProvider()
    return strategy


class AutoWhitelist(BaseStrategy):
    @informative("1h")
    def populate_indicators_1h(self, dataframe, metadata):
        return dataframe


class AutoTwoTimeframes(BaseStrategy):
    @informative("1h")
    def populate_indicators_1h(self, dataframe, metadata):
        return dataframe

    @informative("4h")
    def populate_indicators_4h(self, dataframe, metadata):
        return dataframe


class AutoFixedAsset(BaseStrategy):
    @informative("1d", "BTC/USDT")
    def populate_indicators_btc_1d(self, dataframe, metadata):
        return dataframe


def test_nothing_defined_gives_empty_list():
    result = make(BaseStrategy).gather_informative_pairs()
    # 0 user pairs + 0 automatic pairs = 0 entries
    assert result == []


def test_user_defined_full_tuples_are_returned():
    pairs = [
        ("BTC/USDT", "1h", CandleType.SPOT),
        ("LTC/USDT", "15m", CandleType.SPOT),
    ]
    result = make(BaseStrategy, pairs).gather_informative_pairs()
    # 2 distinct user pairs + 0 automatic = 2 entries
    assert isinstance(result, list)
    assert len(result) == 2
    assert set(result) == set(pairs)


def test_user_defined_explicit_candle_type_is_preserved():
    pairs = [("BTC/USDT", "1h", CandleType.MARK)]
    result = make(BaseStrategy, pairs).gather_informative_pairs()
    # 1 user entry, with its stated candle type
    assert result == [("BTC/USDT", "1h", CandleType.MARK)]


def test_user_defined_two_tuple_gets_spot_candle_type_in_spot_mode():
    result = make(BaseStrategy, [("BTC/USDT", "1h")]).gather_informative_pairs()
    # (pair, timeframe) + spot market candle type = 3-element entry
    assert result == [("BTC/USDT", "1h", CandleType.SPOT)]


def test_automatic_pairs_cover_whitelist():
    result = make(AutoWhitelist).gather_informative_pairs()
    # 2 whitelist pairs x 1 timeframe = 2 entries
    assert len(result) == 2
    assert set(result) == {
        ("ETH/USDT", "1h", CandleType.SPOT),
        ("XRP/USDT", "1h", CandleType.SPOT),
    }


def test_automatic_pairs_cover_every_decorated_timeframe():
    result = make(AutoTwoTimeframes).gather_informative_pairs()
    # 2 whitelist pairs x 2 timeframes = 4 entries
    assert len(result) == 4
    assert set(result) == {
        ("ETH/USDT", "1h", CandleType.SPOT),
        ("XRP/USDT", "1h", CandleType.SPOT),
        ("ETH/USDT", "4h", CandleType.SPOT),
        ("XRP/USDT", "4h", CandleType.SPOT),
    }


def test_automatic_fixed_asset():
    result = make(AutoFixedAsset).gather_informative_pairs()
    # 1 named asset x 1 timeframe = 1 entry, not one per whitelist pair
    assert result == [("BTC/USDT", "1d", CandleType.SPOT)]


@pytest.mark.parametrize("cls, automatic", [
    (AutoWhitelist, {("ETH/USDT", "1h", CandleType.SPOT),
                     ("XRP/USDT", "1h", CandleType.SPOT)}),
    (AutoFixedAsset, {("BTC/USDT", "1d", CandleType.SPOT)}),
])
def test_user_and_automatic_pairs_are_combined(cls, automatic):
    user = ("LTC/USDT", "15m", CandleType.SPOT)
    result = make(cls, [user]).gather_informative_pairs()
    # 1 user entry + len(automatic) distinct entries (2 or 1) = 3 or 2
    assert len(result) == 1 + len(automatic)
    assert set(result) == automatic | {user}

# NOT SETTLED: a pair and timeframe defined more than once (by the user, automatically, or both), should it appear once or once per definition?
# NOT SETTLED: an entry given without a candle type in a non-spot trading mode such as futures, which candle type should be filled in?
