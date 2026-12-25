import pytest
from datetime import datetime, timezone

from freqtrade.util.datetime_helpers import format_date


def test_none_returns_empty_string_by_default():
    # date is None and fallback defaults to '' -> ''
    assert format_date(None) == ""


@pytest.mark.parametrize("fallback", ["N/A", "-", "no date", ""])
def test_none_returns_keyword_fallback(fallback):
    # date is None -> the supplied fallback
    assert format_date(None, fallback=fallback) == fallback


def test_none_returns_positional_fallback():
    # second positional argument is fallback -> "never"
    assert format_date(None, "never") == "never"


@pytest.mark.parametrize(
    "date",
    [
        datetime(2023, 5, 17, 13, 45, 30),
        datetime(2023, 5, 17, 13, 45, 30, tzinfo=timezone.utc),
    ],
)
def test_datetime_returns_non_empty_string(date):
    # date is not None -> a formatted, therefore non-empty, string
    result = format_date(date)
    assert isinstance(result, str)
    assert result != ""


def test_fallback_is_ignored_for_a_real_date():
    date = datetime(2023, 5, 17, 13, 45, 30, tzinfo=timezone.utc)
    # fallback applies only to None -> same string with or without it
    result = format_date(date, fallback="unused-fallback")
    assert result == format_date(date)
    assert result != "unused-fallback"


def test_different_dates_give_different_strings():
    first = datetime(2023, 5, 17, 13, 45, 30, tzinfo=timezone.utc)
    second = datetime(2024, 11, 3, 13, 45, 30, tzinfo=timezone.utc)
    # 2023-05-17 and 2024-11-03 are different dates -> different strings
    assert format_date(first) != format_date(second)


# LOOKS WRONG: "Returns an empty string if date is None", I would expect "returns fallback (empty string by default) if date is None", because the fallback parameter is documented as the value returned for None.

# NOT SETTLED: the output format is not given (field order, separators, whether time, seconds or timezone are included, and any timezone conversion), so which exact format should a datetime be rendered in?
