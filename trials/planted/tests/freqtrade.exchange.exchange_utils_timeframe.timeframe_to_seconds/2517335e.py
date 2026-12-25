import pytest

from freqtrade.exchange.exchange_utils_timeframe import timeframe_to_seconds


@pytest.mark.parametrize(
    "timeframe, expected",
    [
        ("1m", 60),  # 1 * 60
        ("5m", 300),  # 5 * 60
        ("1h", 3600),  # 1 * 60 * 60
        ("1d", 86400),  # 1 * 24 * 3600
        ("1w", 604800),  # 1 * 7 * 86400
    ],
)
def test_documented_examples(timeframe, expected):
    assert timeframe_to_seconds(timeframe) == expected


@pytest.mark.parametrize(
    "timeframe, expected",
    [
        ("3m", 180),  # 3 * 60
        ("15m", 900),  # 15 * 60
        ("30m", 1800),  # 30 * 60
        ("2h", 7200),  # 2 * 3600
        ("4h", 14400),  # 4 * 3600
        ("12h", 43200),  # 12 * 3600
        ("3d", 259200),  # 3 * 86400
        ("2w", 1209600),  # 2 * 604800
    ],
)
def test_other_multiples(timeframe, expected):
    assert timeframe_to_seconds(timeframe) == expected


@pytest.mark.parametrize("timeframe", ["1m", "5m", "1h", "1d", "1w"])
def test_returns_int(timeframe):
    assert isinstance(timeframe_to_seconds(timeframe), int)


@pytest.mark.parametrize(
    "larger, smaller, ratio",
    [
        ("1h", "1m", 60),  # 3600 / 60
        ("1d", "1h", 24),  # 86400 / 3600
        ("1w", "1d", 7),  # 604800 / 86400
    ],
)
def test_units_are_consistent(larger, smaller, ratio):
    assert timeframe_to_seconds(larger) == ratio * timeframe_to_seconds(smaller)


# NOT SETTLED: the length of calendar units such as '1M' or '1y' is not given; how many days should a month and a year count as?
