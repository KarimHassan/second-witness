import datetime

import pytest
import pyparsing as pp
from pyparsing.common import pyparsing_common


def _num(name):
    return pp.Word(pp.nums)(name)


def _expr(*names):
    """Space-separated integer fields carrying the given results names."""
    expr = pp.Empty()
    for name in names:
        expr = expr + _num(name)
    return expr.add_parse_action(pyparsing_common.as_datetime)


def _parse(expr, text):
    result = expr.parse_string(text, parse_all=True)
    assert len(result) == 1
    return result[0]


def test_iso8601_date_converts_to_datetime_at_midnight():
    expr = pyparsing_common.iso8601_date.copy().add_parse_action(
        pyparsing_common.as_datetime
    )
    value = _parse(expr, "1999-12-31")
    assert isinstance(value, datetime.datetime)
    # year 1999, month 12, day 31; omitted time defaults to 00:00:00
    assert value == datetime.datetime(1999, 12, 31, 0, 0, 0)


def test_iso8601_datetime_uses_all_fields():
    expr = pyparsing_common.iso8601_datetime.copy().add_parse_action(
        pyparsing_common.as_datetime
    )
    value = _parse(expr, "2023-07-14T13:45:30")
    # 2023-07-14, 13 h, 45 min, 30 s
    assert value == datetime.datetime(2023, 7, 14, 13, 45, 30)


def test_iso8601_datetime_keeps_fractional_seconds():
    expr = pyparsing_common.iso8601_datetime.copy().add_parse_action(
        pyparsing_common.as_datetime
    )
    value = _parse(expr, "2023-07-14T13:45:30.250")
    # 0.250 s * 1_000_000 = 250_000 microseconds
    assert value == datetime.datetime(2023, 7, 14, 13, 45, 30, 250000)


def test_custom_expression_with_all_fields():
    expr = _expr("year", "month", "day", "hour", "minute", "second")
    # fields taken in order: 2001, 2, 3, 4, 5, 6
    assert _parse(expr, "2001 2 3 4 5 6") == datetime.datetime(2001, 2, 3, 4, 5, 6)


def test_results_names_not_position_determine_fields():
    expr = _expr("day", "month", "year")
    # day=25, month=8, year=2010
    assert _parse(expr, "25 8 2010") == datetime.datetime(2010, 8, 25)


def test_omitted_month_day_and_time_default():
    expr = _expr("year")
    # month -> 1, day -> 1, time -> 00:00:00
    assert _parse(expr, "1987") == datetime.datetime(1987, 1, 1, 0, 0, 0)


def test_omitted_day_and_time_default():
    expr = _expr("year", "month")
    # day -> 1, time -> 00:00:00
    assert _parse(expr, "1987 6") == datetime.datetime(1987, 6, 1, 0, 0, 0)


def test_omitted_month_defaults_to_january():
    expr = _expr("year", "day")
    # month -> 1, day given as 20
    assert _parse(expr, "1987 20") == datetime.datetime(1987, 1, 20)


def test_omitted_minute_and_second_default_to_zero():
    expr = _expr("year", "month", "day", "hour")
    # hour=17, minute -> 0, second -> 0
    assert _parse(expr, "2020 3 4 17") == datetime.datetime(2020, 3, 4, 17, 0, 0)


def test_leap_day_is_valid():
    expr = _expr("year", "month", "day")
    # 2024 is divisible by 4 and not by 100, so Feb has 29 days
    assert _parse(expr, "2024 2 29") == datetime.datetime(2024, 2, 29)


@pytest.mark.parametrize(
    "text, field",
    [
        ("2023 2 29 0 0 0", "day"),  # 2023 is not a leap year: Feb has 28 days
        ("2023 4 31 0 0 0", "day"),  # April has 30 days
        ("2023 13 1 0 0 0", "month"),  # months run 1..12
        ("2023 1 1 24 0 0", "hour"),  # hours run 0..23
        ("2023 1 1 0 60 0", "minute"),  # minutes run 0..59
    ],
)
def test_invalid_date_raises_parse_exception_naming_field(text, field):
    expr = _expr("year", "month", "day", "hour", "minute", "second")
    with pytest.raises(pp.ParseException) as excinfo:
        expr.parse_string(text, parse_all=True)
    assert field in excinfo.value.msg.lower()


def test_invalid_iso8601_date_raises_parse_exception():
    expr = pyparsing_common.iso8601_date.copy().add_parse_action(
        pyparsing_common.as_datetime
    )
    # 2023 is not a leap year, so 2023-02-29 does not exist
    with pytest.raises(pp.ParseException):
        expr.parse_string("2023-02-29", parse_all=True)


# NOT SETTLED: "Omitted fields will default to fields from Jan 1, 00:00:00" names no year; which year should be used when the year is omitted?
# NOT SETTLED: ISO8601 datetimes may carry "Z" or a UTC offset; should the result be timezone-aware, converted to UTC, or naive with the offset ignored?
