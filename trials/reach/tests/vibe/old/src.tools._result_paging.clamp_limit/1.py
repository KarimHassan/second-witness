import numpy as np
import pytest

from src.tools._result_paging import clamp_limit


@pytest.mark.parametrize(
    "value, expected",
    [
        (2, 2),    # 1 <= 2 <= 100, unchanged
        (37, 37),  # 1 <= 37 <= 100, unchanged
        (99, 99),  # 1 <= 99 <= 100, unchanged
    ],
)
def test_in_range_value_is_returned_unchanged(value, expected):
    assert clamp_limit(value, default=10, maximum=100) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1),      # lower end of the range [1, 100]
        (100, 100),  # the cap is inclusive
    ],
)
def test_range_endpoints_are_inclusive(value, expected):
    assert clamp_limit(value, default=10, maximum=100) == expected


@pytest.mark.parametrize("value", [101, 500, 10**12])
def test_value_above_cap_is_reduced_to_cap(value):
    # min(value, 100) = 100
    assert clamp_limit(value, default=10, maximum=100) == 100


@pytest.mark.parametrize("value", [0, -1, -500])
def test_value_below_one_is_raised_to_one(value):
    # max(value, 1) = 1
    assert clamp_limit(value, default=10, maximum=100) == 1


def test_absent_value_uses_default():
    # None is absent, so the default of 25 applies; 1 <= 25 <= 100
    assert clamp_limit(None, default=25, maximum=100) == 25


@pytest.mark.parametrize("value", ["abc", "", "ten", [], {}, object()])
def test_non_numeric_value_uses_default(value):
    # non-numeric, so the default of 25 applies; 1 <= 25 <= 100
    assert clamp_limit(value, default=25, maximum=100) == 25


def test_default_above_cap_still_returns_at_most_cap():
    # default 500 exceeds the range [1, 100], so min(500, 100) = 100
    assert clamp_limit(None, default=500, maximum=100) == 100


@pytest.mark.parametrize("default", [0, -5])
def test_default_below_one_still_returns_at_least_one(default):
    # max(default, 1) = 1
    assert clamp_limit(None, default=default, maximum=100) == 1


def test_cap_of_one_always_gives_one():
    # the range [1, 1] contains only 1
    assert clamp_limit(50, default=10, maximum=1) == 1


def test_numpy_integer_is_treated_as_numeric():
    # 1 <= 42 <= 100, unchanged
    assert clamp_limit(np.int64(42), default=10, maximum=100) == 42


@pytest.mark.parametrize("value", [None, "abc", -3, 0, 7, 1000, 2.5])
def test_result_is_an_integer_within_range(value):
    result = clamp_limit(value, default=10, maximum=50)
    assert isinstance(result, (int, np.integer))
    assert 1 <= result <= 50  # documented range is [1, cap]


# NOT SETTLED: numeric strings such as "25" may count as numeric or non-numeric; should they be parsed or replaced by the default?
# NOT SETTLED: a fractional count such as 2.7 has no stated conversion to int; should it be truncated, rounded, rounded up or replaced by the default?
