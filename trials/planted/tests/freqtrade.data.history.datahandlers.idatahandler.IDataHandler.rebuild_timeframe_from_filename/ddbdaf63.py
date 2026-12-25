import pytest

from freqtrade.data.history.datahandlers.idatahandler import IDataHandler


@pytest.mark.parametrize(
    "from_file, expected",
    [
        ("1mo", "1M"),  # "1" + ("mo" -> "M") = "1M"
        ("3mo", "3M"),  # "3" + ("mo" -> "M") = "3M"
        ("6mo", "6M"),  # "6" + ("mo" -> "M") = "6M"
        ("12mo", "12M"),  # "12" + ("mo" -> "M") = "12M"
    ],
)
def test_monthly_timeframe_mo_is_replaced_with_capital_m(from_file, expected):
    assert IDataHandler.rebuild_timeframe_from_filename(from_file) == expected


@pytest.mark.parametrize(
    "timeframe",
    [
        "1m",  # no "mo" present, so minutes stay "1m"
        "5m",  # no "mo" present -> "5m"
        "15m",  # no "mo" present -> "15m"
        "30m",  # no "mo" present -> "30m"
        "1h",  # no "mo" present -> "1h"
        "4h",  # no "mo" present -> "4h"
        "1d",  # no "mo" present -> "1d"
        "1w",  # no "mo" present -> "1w"
        "1y",  # no "mo" present -> "1y"
    ],
)
def test_timeframe_without_mo_is_unchanged(timeframe):
    assert IDataHandler.rebuild_timeframe_from_filename(timeframe) == timeframe


def test_already_capital_m_timeframe_is_unchanged():
    # "1M" contains no "mo", so there is nothing to replace
    assert IDataHandler.rebuild_timeframe_from_filename("1M") == "1M"


def test_minute_and_month_remain_distinct():
    minute = IDataHandler.rebuild_timeframe_from_filename("1m")  # no "mo" -> "1m"
    month = IDataHandler.rebuild_timeframe_from_filename("1mo")  # "mo" -> "M" = "1M"
    assert minute == "1m"
    assert month == "1M"
    assert minute != month


def test_return_type_is_str():
    result = IDataHandler.rebuild_timeframe_from_filename("1mo")  # "1M", a str
    assert isinstance(result, str)


# LOOKS WRONG: the docstring says it "converts timeframe from disk to file", I would expect "from filename (disk) to timeframe", because the method name and the mo-to-M replacement describe reading a stored name back.

# NOT SETTLED: the docstring names only lowercase "mo"; should "Mo" or "MO" in a filename also become "M", or be left unchanged?
