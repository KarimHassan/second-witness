import calendar
import datetime as dt

import numpy as np
import pytest
import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import months_between_sql
from sqlglot.generator import Generator


def _render():
    node = exp.MonthsBetween(this=exp.column("d1"), expression=exp.column("d2"))
    return months_between_sql(Generator(), node)


def _as_date(value):
    if isinstance(value, str):
        return dt.date.fromisoformat(value[:10])
    return value


def _last_day(d):
    return d.replace(day=calendar.monthrange(d.year, d.month)[1])


def _eval(node, env):
    """Evaluate the parsed SQL returned by the function on concrete dates."""
    if isinstance(node, exp.Column):
        return env[node.name.lower()]
    if isinstance(node, exp.Literal):
        return node.this if node.is_string else float(node.this)
    if isinstance(node, exp.Paren):
        return _eval(node.this, env)
    if isinstance(node, exp.Neg):
        return -_eval(node.this, env)
    if isinstance(node, (exp.Cast, exp.TryCast)):
        value = _eval(node.this, env)
        target = node.to.sql().upper()
        if "DATE" in target or "TIMESTAMP" in target:
            return _as_date(value)
        if "INT" in target:
            return int(value)
        return float(value)
    if isinstance(node, exp.TsOrDsToDate):
        return _as_date(_eval(node.this, env))
    if isinstance(node, exp.Day):
        return _as_date(_eval(node.this, env)).day
    if isinstance(node, exp.Month):
        return _as_date(_eval(node.this, env)).month
    if isinstance(node, exp.Year):
        return _as_date(_eval(node.this, env)).year
    if isinstance(node, exp.Extract):
        part = node.this.name.lower()
        return getattr(_as_date(_eval(node.expression, env)), part)
    if isinstance(node, exp.LastDay):
        return _last_day(_as_date(_eval(node.this, env)))
    if isinstance(node, exp.DateDiff):
        assert node.text("unit").upper() == "MONTH"
        end = _as_date(_eval(node.this, env))
        start = _as_date(_eval(node.expression, env))
        return (end.year - start.year) * 12 + end.month - start.month
    if isinstance(node, exp.Case):
        base = node.args.get("this")
        for branch in node.args["ifs"]:
            condition = _eval(branch.this, env)
            if base is not None:
                condition = _eval(base, env) == condition
            if condition:
                return _eval(branch.args["true"], env)
        default = node.args.get("default")
        return None if default is None else _eval(default, env)
    if isinstance(node, exp.If):
        branch = "true" if _eval(node.this, env) else "false"
        return _eval(node.args[branch], env)
    if isinstance(node, exp.Not):
        return not _eval(node.this, env)

    operators = {
        exp.Add: lambda a, b: a + b,
        exp.Sub: lambda a, b: a - b,
        exp.Mul: lambda a, b: a * b,
        exp.Div: lambda a, b: a / b,
        exp.EQ: lambda a, b: a == b,
        exp.NEQ: lambda a, b: a != b,
        exp.And: lambda a, b: a and b,
        exp.Or: lambda a, b: a or b,
    }
    for kind, operator in operators.items():
        if isinstance(node, kind):
            return operator(_eval(node.this, env), _eval(node.expression, env))

    raise AssertionError(f"Evaluator does not support node: {node!r}")


def _months_between(date1, date2):
    tree = sqlglot.parse_one(_render())
    env = {"d1": dt.date.fromisoformat(date1), "d2": dt.date.fromisoformat(date2)}
    return _eval(tree, env)


def _check(date1, date2, expected):
    assert np.isclose(_months_between(date1, date2), expected, rtol=0, atol=1e-6)


def test_returns_sql_string():
    result = _render()
    assert isinstance(result, str)
    assert result.strip()


def test_same_date():
    # 0 months + (15 - 15) / 31 = 0
    _check("2024-03-15", "2024-03-15", 0.0)


def test_same_day_of_month():
    # 3 months + (15 - 15) / 31 = 3
    _check("2024-06-15", "2024-03-15", 3.0)


def test_positive_fraction():
    # 2 months + (20 - 10) / 31 = 2 + 10/31
    _check("2024-05-20", "2024-03-10", 2 + 10 / 31)


def test_negative_fraction():
    # 2 months + (10 - 20) / 31 = 2 - 10/31
    _check("2024-05-10", "2024-03-20", 2 - 10 / 31)


def test_reversed_arguments_give_negative_result():
    # -2 months + (10 - 20) / 31 = -2 - 10/31
    _check("2024-03-10", "2024-05-20", -2 - 10 / 31)


def test_within_same_month():
    # 0 months + (25 - 5) / 31 = 20/31
    _check("2024-07-25", "2024-07-05", 20 / 31)


def test_across_year_boundary():
    # DATEDIFF = 1 month; 1 + (5 - 25) / 31 = 1 - 20/31
    _check("2024-01-05", "2023-12-25", 1 - 20 / 31)


def test_multiple_years():
    # DATEDIFF = 3*12 + 2 = 38; 38 + (12 - 4) / 31 = 38 + 8/31
    _check("2024-05-12", "2021-03-04", 38 + 8 / 31)


def test_divisor_is_31_in_30_day_month():
    # 0 months + (16 - 1) / 31 = 15/31
    _check("2024-04-16", "2024-04-01", 15 / 31)


def test_both_last_day_leap_february_and_january():
    # both month ends: 1 month + 0 = 1
    _check("2024-02-29", "2024-01-31", 1.0)


def test_both_last_day_non_leap_february_and_march():
    # both month ends: 1 month + 0 = 1
    _check("2023-03-31", "2023-02-28", 1.0)


def test_both_last_day_reversed():
    # both month ends: -1 month + 0 = -1
    _check("2024-04-30", "2024-05-31", -1.0)


def test_both_last_day_across_years():
    # both month ends: DATEDIFF = 12 + (2 - 2) = 12; fraction = 0
    _check("2024-02-29", "2023-02-28", 12.0)


def test_only_first_date_is_last_day():
    # 1 month + (29 - 15) / 31 = 1 + 14/31
    _check("2024-02-29", "2024-01-15", 1 + 14 / 31)


def test_only_second_date_is_last_day():
    # 1 month + (15 - 31) / 31 = 1 - 16/31
    _check("2024-02-15", "2024-01-31", 1 - 16 / 31)


def test_february_28_in_leap_year_is_not_last_day():
    # 2024-02-28 is not a month end: 1 month + (28 - 31) / 31 = 1 - 3/31
    _check("2024-02-28", "2024-01-31", 1 - 3 / 31)


@pytest.mark.parametrize(
    "date1, date2, expected",
    [
        ("2024-03-01", "2024-02-29", 1 - 28 / 31),  # 1 + (1 - 29) / 31
        ("2024-02-01", "2024-01-31", 1 - 30 / 31),  # 1 + (1 - 31) / 31
        ("2024-01-31", "2024-01-01", 30 / 31),  # 0 + (31 - 1) / 31
        ("2024-04-30", "2024-03-30", 1.0),  # 1 + (30 - 30) / 31
    ],
)
def test_month_edge_cases(date1, date2, expected):
    _check(date1, date2, expected)
