import calendar
import datetime as dt
import re
import sqlite3

import pytest
from sqlglot import parse_one
from sqlglot.dialects.dialect import Dialect, months_between_sql


# The generated DuckDB SQL is run in SQLite, with the date functions defined here.
def _date(value):
    return dt.date.fromisoformat(str(value)[:10])


def _day(value):
    return _date(value).day


def _last_day(value):
    d = _date(value)
    return d.replace(day=calendar.monthrange(d.year, d.month)[1]).isoformat()


def _date_diff(unit, start, end):
    assert unit.lower() == "month"
    s, e = _date(start), _date(end)
    return (e.year - s.year) * 12 + (e.month - s.month)


def _generate():
    expression = parse_one("MONTHS_BETWEEN(d1, d2)", read="snowflake")
    generator = Dialect.get_or_raise("duckdb").generator()
    return months_between_sql(generator, expression)


def _evaluate(date1, date2):
    sql = _generate()
    # SQLite has no date types, so keep ISO strings intact through casts.
    sql = re.sub(r"\bAS (DATE|TIMESTAMP)\)", "AS TEXT)", sql, flags=re.IGNORECASE)
    connection = sqlite3.connect(":memory:")
    try:
        connection.create_function("DAY", 1, _day)
        connection.create_function("DAYOFMONTH", 1, _day)
        connection.create_function("LAST_DAY", 1, _last_day)
        connection.create_function("DATE_DIFF", 3, _date_diff)
        connection.create_function("DATEDIFF", 3, _date_diff)
        query = f"SELECT {sql} FROM (SELECT ? AS d1, ? AS d2)"
        return connection.execute(query, (date1, date2)).fetchone()[0]
    finally:
        connection.close()


def _check(date1, date2, expected):
    assert _evaluate(date1, date2) == pytest.approx(expected, abs=1e-6)


def test_returns_sql_string():
    result = _generate()
    assert isinstance(result, str)
    assert "31" in result


def test_same_date():
    # 0 months + (15 - 15) / 31 = 0
    _check("2024-03-15", "2024-03-15", 0.0)


def test_same_day_of_month():
    # 2 months + (15 - 15) / 31 = 2
    _check("2024-03-15", "2024-01-15", 2.0)


def test_positive_fraction():
    # 2 months + (20 - 10) / 31
    _check("2024-03-20", "2024-01-10", 2 + 10 / 31)


def test_negative_fraction_with_positive_months():
    # 2 months + (10 - 20) / 31
    _check("2024-03-10", "2024-01-20", 2 - 10 / 31)


def test_reversed_order_is_negative():
    # -2 months + (10 - 20) / 31
    _check("2024-01-10", "2024-03-20", -2 - 10 / 31)


def test_adjacent_days_across_month_boundary():
    # 1 month + (1 - 31) / 31 = 1 / 31
    _check("2024-02-01", "2024-01-31", 1 / 31)


def test_across_years():
    # DATEDIFF = 13 months; 13 + (5 - 25) / 31
    _check("2025-01-05", "2023-12-25", 13 - 20 / 31)


def test_both_last_day_leap_february():
    # both month ends: 1 month + 0
    _check("2024-02-29", "2024-01-31", 1.0)


def test_both_last_day_reversed():
    # both month ends: -2 months + 0
    _check("2023-02-28", "2023-04-30", -2.0)


def test_both_last_day_across_years():
    # both month ends: 14 months + 0
    _check("2024-02-29", "2022-12-31", 14.0)


def test_february_28_in_leap_year_is_not_last_day():
    # 1 month + (28 - 31) / 31
    _check("2024-02-28", "2024-01-31", 1 - 3 / 31)


def test_only_first_date_is_last_day():
    # 1 month + (30 - 15) / 31
    _check("2024-04-30", "2024-03-15", 1 + 15 / 31)


def test_only_second_date_is_last_day():
    # 1 month + (15 - 29) / 31
    _check("2024-03-15", "2024-02-29", 1 - 14 / 31)
