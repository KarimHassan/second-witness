import numpy as np
import pytest

from src.tools._result_paging import clamp_limit


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1),     # 1 <= 1 <= 100, unchanged
        (2, 2),     # 1 <= 2 <= 100, unchanged
        (37, 37),   # 1 <= 37 <= 100, unchanged
        (99, 99),   # 1 <= 99 <= 100, unchanged
        (100, 100), # cap is inclusive
    ],
)
def test_in_range_value_is_returned(value, expected):
    assert clamp_limit(value, default=20, maximum=100) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (101, 100),     # min(101, 100) = 100
        (5000, 100),    # min(5000, 100) = 100
        (10**12, 100),  # min(10**12, 100) = 100
    ],
)
def test_value_above_cap_is_capped(value, expected):
    assert clamp_limit(value, default=20, maximum=100) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, 1),    # max(0, 1) = 1
        (-1, 1),   # max(-1, 1) = 1
        (-500, 1), # max(-500, 1) = 1
    ],
)
def test_value_below_one_is_raised_to_one(value, expected):
    assert clamp_limit(value, default=20, maximum=100) == expected


def test_absent_value_uses_default():
    # None is absent, so default 20, which lies in [1, 100]
    assert clamp_limit(None, default=20, maximum=100) == 20


@pytest.mark.parametrize("value", ["abc", "ten rows", object(), [], {}])
def test_non_numeric_value_uses_default(value):
    # non-numeric, so default 20, which lies in [1, 100]
    assert clamp_limit(value, default=20, maximum=100) == 20


def test_default_above_cap_is_bounded_when_used():
    # default 500 is used, then min(500, 100) = 100
    assert clamp_limit(None, default=500, maximum=100) == 100


def test_default_below_one_is_bounded_when_used():
    # default -5 is used, then max(-5, 1) = 1
    assert clamp_limit(None, default=-5, maximum=100) == 1


def test_cap_of_one():
    # min(50, 1) = 1
    assert clamp_limit(50, default=1, maximum=1) == 1


def test_whole_valued_float():
    # 25.0 is the count 25, within [1, 100]
    result = clamp_limit(25.0, default=20, maximum=100)
    assert result == 25
    assert isinstance(result, int)


def test_numpy_integer():
    # np.int64(250) is numeric, min(250, 100) = 100
    result = clamp_limit(np.int64(250), default=20, maximum=100)
    assert result == 100
    assert isinstance(result, int)


# NOT SETTLED: fractional row counts such as 2.7 have no stated conversion. Should they be truncated, rounded, rounded up, or replaced by the default?
# NOT SETTLED: numeric strings such as "25" could count as numeric or non-numeric. Should they be parsed, or should they fall back to the default?
