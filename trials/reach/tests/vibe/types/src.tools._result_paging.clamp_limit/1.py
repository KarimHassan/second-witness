import numpy as np
import pytest

from src.tools._result_paging import clamp_limit


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1),    # lower bound: max(1, min(1, 100)) = 1
        (2, 2),    # max(1, min(2, 100)) = 2
        (37, 37),  # max(1, min(37, 100)) = 37
        (99, 99),  # max(1, min(99, 100)) = 99
        (100, 100),  # inclusive cap: min(100, 100) = 100
    ],
)
def test_in_range_value_is_returned(value, expected):
    assert clamp_limit(value, default=20, maximum=100) == expected


@pytest.mark.parametrize("value", [101, 500, 10**12])
def test_value_above_cap_is_reduced_to_cap(value):
    # min(value, 100) = 100
    assert clamp_limit(value, default=20, maximum=100) == 100


@pytest.mark.parametrize("value", [0, -1, -500])
def test_value_below_one_is_raised_to_one(value):
    # max(1, value) = 1
    assert clamp_limit(value, default=20, maximum=100) == 1


def test_absent_value_uses_default():
    # None is absent, so the result is the default, 20
    assert clamp_limit(None, default=20, maximum=100) == 20


@pytest.mark.parametrize("value", ["abc", "", "ten rows", object(), [], {}])
def test_non_numeric_value_uses_default(value):
    # non-numeric, so the result is the default, 20
    assert clamp_limit(value, default=20, maximum=100) == 20


@pytest.mark.parametrize("value", [None, "abc"])
def test_fallback_result_stays_within_range_when_default_exceeds_cap(value):
    result = clamp_limit(value, default=500, maximum=100)
    # documented return range: 1 <= result <= 100
    assert 1 <= result <= 100


@pytest.mark.parametrize("value", [None, "abc"])
def test_fallback_result_stays_within_range_when_default_below_one(value):
    result = clamp_limit(value, default=-5, maximum=100)
    # documented return range: 1 <= result <= 100
    assert 1 <= result <= 100


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.int64(7), 7),      # max(1, min(7, 50)) = 7
        (np.int32(80), 50),    # min(80, 50) = 50
        (np.int64(-3), 1),     # max(1, -3) = 1
    ],
)
def test_numpy_integers_are_bounded(value, expected):
    assert clamp_limit(value, default=10, maximum=50) == expected


@pytest.mark.parametrize("value", [5, 1000, -2, None, "abc"])
def test_return_type_is_int(value):
    result = clamp_limit(value, default=10, maximum=50)
    assert isinstance(result, int)


def test_cap_of_one_always_gives_one():
    # max(1, min(25, 1)) = 1
    assert clamp_limit(25, default=1, maximum=1) == 1


# NOT SETTLED: numeric strings such as "25", Should they be parsed as the number 25 or treated as non-numeric and replaced by the default?
# NOT SETTLED: fractional values such as 2.7, Should they be truncated to 2, rounded to 3, or replaced by the default?
