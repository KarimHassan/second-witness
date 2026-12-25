import numpy as np
import pytest

from src.tools._result_paging import clamp_limit


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1),      # lower bound: 1 is within [1, 100]
        (2, 2),      # within [1, 100]
        (37, 37),    # within [1, 100]
        (99, 99),    # within [1, 100]
        (100, 100),  # inclusive cap: 100 is allowed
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
    # None is absent, so the default of 20 applies; 20 is within [1, 100]
    assert clamp_limit(None, default=20, maximum=100) == 20


@pytest.mark.parametrize("value", ["abc", "ten", object(), [], {}])
def test_non_numeric_value_uses_default(value):
    # non-numeric, so the default of 20 applies; 20 is within [1, 100]
    assert clamp_limit(value, default=20, maximum=100) == 20


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.int64(7), 7),      # within [1, 100]
        (np.int32(250), 100),  # min(250, 100) = 100
        (np.int64(-3), 1),     # max(-3, 1) = 1
    ],
)
def test_numpy_integers_are_bounded(value, expected):
    assert clamp_limit(value, default=20, maximum=100) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (5.0, 5),      # whole number within [1, 100]
        (250.0, 100),  # min(250, 100) = 100
        (-4.0, 1),     # max(-4, 1) = 1
    ],
)
def test_whole_floats_are_bounded(value, expected):
    result = clamp_limit(value, default=20, maximum=100)
    assert result == expected
    assert isinstance(result, int)


def test_cap_of_one():
    # the only count in [1, 1] is 1
    assert clamp_limit(50, default=1, maximum=1) == 1


@pytest.mark.parametrize("value", [None, "abc"])
def test_fallback_result_stays_within_cap(value):
    # default 500 exceeds the cap, but the return must lie in [1, 100]
    result = clamp_limit(value, default=500, maximum=100)
    assert 1 <= result <= 100


@pytest.mark.parametrize("value", [None, "abc"])
def test_fallback_result_is_at_least_one(value):
    # default 0 is below one, but the return must lie in [1, 100]
    result = clamp_limit(value, default=0, maximum=100)
    assert 1 <= result <= 100


# NOT SETTLED: numeric strings such as "50", Should they be parsed as the number 50 or treated as non-numeric and replaced by the default?
# NOT SETTLED: fractional values such as 2.7, Should they be truncated, rounded, rounded up, or treated as invalid?
