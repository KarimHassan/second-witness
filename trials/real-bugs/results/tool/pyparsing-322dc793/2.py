import datetime

import pytest
from pyparsing import Literal, ParseException, Suppress, Word, nums
from pyparsing.common import pyparsing_common


def _date_parser():
    return pyparsing_common.iso8601_date.copy().add_parse_action(
        pyparsing_common.as_datetime
    )


def _datetime_parser():
    return pyparsing_common.iso8601_datetime.copy().add_parse_action(
        pyparsing_common.as_datetime
    )


def _parse(parser, text):
    return parser.parse_string(text, parse_all=True)[0]


def test_full_date_gives_midnight_datetime():
    result = _parse(_date_parser(), "1999-12-31")
    assert isinstance(result, datetime.datetime)
    # year 1999, month 12, day 31; omitted time -> 00:00:00
    assert result == datetime.datetime(1999, 12, 31, 0, 0, 0)


def test_omitted_day_defaults_to_first():
    # 2023-07, omitted day -> 1
    assert _parse(_date_parser(), "2023-07") == datetime.datetime(2023, 7, 1)


def test_omitted_month_and_day_default_to_january_first():
    # 2023, omitted month -> 1, omitted day -> 1
    assert _parse(_date_parser(), "2023") == datetime.datetime(2023, 1, 1)


def test_full_datetime():
    # each field is taken directly from the text
    expected = datetime.datetime(1999, 12, 31, 23, 59, 58)
    assert _parse(_datetime_parser(), "1999-12-31T23:59:58") == expected


def test_datetime_with_omitted_seconds():
    # 14:45, omitted second -> 0
    expected = datetime.datetime(2001, 2, 3, 14, 45, 0)
    assert _parse(_datetime_parser(), "2001-02-03T14:45") == expected


def test_fractional_seconds_are_kept():
    # 6.5 s = 6 s + 0.5 * 1_000_000 us = 6 s + 500000 us
    expected = datetime.datetime(2001, 2, 3, 4, 5, 6, 500000)
    assert _parse(_datetime_parser(), "2001-02-03T04:05:06.5") == expected


def test_leap_day_is_valid():
    # 2024 / 4 = 506 exactly, not a century, so Feb 29 exists
    assert _parse(_date_parser(), "2024-02-29") == datetime.datetime(2024, 2, 29)


def test_custom_expression_with_all_date_fields():
    expr = (
        Word(nums)("day")
        + Suppress("/")
        + Word(nums)("month")
        + Suppress("/")
        + Word(nums)("year")
    ).add_parse_action(pyparsing_common.as_datetime)
    # day 25, month 3, year 2020
    assert _parse(expr, "25/3/2020") == datetime.datetime(2020, 3, 25)


def test_custom_expression_with_only_year():
    expr = (Literal("FY") + Word(nums)("year")).add_parse_action(
        pyparsing_common.as_datetime
    )
    # year 2015; month -> 1, day -> 1, time -> 00:00:00
    assert _parse(expr, "FY 2015") == datetime.datetime(2015, 1, 1)


def test_custom_expression_with_year_and_hour():
    expr = (Word(nums)("year") + Word(nums)("hour")).add_parse_action(
        pyparsing_common.as_datetime
    )
    # year 2010, hour 17; month -> 1, day -> 1, minute -> 0, second -> 0
    assert _parse(expr, "2010 17") == datetime.datetime(2010, 1, 1, 17, 0, 0)


def test_custom_expression_with_only_month_defaults_other_fields():
    expr = (Literal("month") + Word(nums)("month")).add_parse_action(
        pyparsing_common.as_datetime
    )
    result = _parse(expr, "month 8")
    # month 8; day -> 1, time -> 00:00:00; the default year is not documented
    assert (result.month, result.day) == (8, 1)
    assert result.time() == datetime.time(0, 0, 0)


@pytest.mark.parametrize(
    "text, field",
    [
        ("2024-13-01", "month"),  # months run 1..12
        ("2024-00-10", "month"),  # there is no month 0
        ("2023-02-29", "day"),  # 2023 is not a leap year, Feb has 28 days
        ("2024-04-31", "day"),  # April has 30 days
    ],
)
def test_invalid_date_raises_parse_exception_naming_field(text, field):
    with pytest.raises(ParseException) as excinfo:
        _date_parser().parse_string(text, parse_all=True)
    assert field in excinfo.value.msg.lower()


def test_invalid_hour_raises_parse_exception_naming_field():
    with pytest.raises(ParseException) as excinfo:
        # hours run 0..23
        _datetime_parser().parse_string("2024-01-01T25:00:00", parse_all=True)
    assert "hour" in excinfo.value.msg.lower()


# NOT SETTLED: "Jan 1" gives no default year; which year should be used when the year is omitted?
# NOT SETTLED: a parsed timezone such as "Z" or "+05:30" could be ignored, applied as an offset or kept as tzinfo; should the result be naive or aware, and in which time?
