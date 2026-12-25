import decimal
import math

import numpy as np
import pytest

from src.paper.matching.schema import parse_order_volume_ratio

PATH = "order_volume_ratio"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.5, 0.5),  # inside (0, 1], returned unchanged
        (0.1, 0.1),  # inside (0, 1], returned unchanged
        (0.25, 0.25),  # 1/4 = 0.25
        (1.0, 1.0),  # closed upper bound
        (1, 1.0),  # integer 1 as a float is 1.0
        (1e-12, 1e-12),  # 1e-12 > 0, so it is in range
        (0.999999999, 0.999999999),  # 1 - 1e-9, below 1
    ],
)
def test_valid_ratio_is_returned_as_float(value, expected):
    result = parse_order_volume_ratio(value, PATH)

    assert type(result) is float
    assert math.isfinite(result)
    assert result == expected


@pytest.mark.parametrize(
    "value",
    [
        0,  # open lower bound
        0.0,  # open lower bound
        -0.0,  # equals 0, which is excluded
        -1e-12,  # below 0
        -0.5,  # below 0
        -1,  # below 0
        math.nextafter(1.0, 2.0),  # smallest float above 1
        1.000001,  # 1 + 1e-6, above 1
        2,  # above 1
        100,  # above 1, must not be read as a percentage or clamped
        10**400,  # far above 1
    ],
)
def test_out_of_range_value_is_rejected_not_clamped(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), np.nan, np.inf],
)
def test_non_finite_value_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [True, False])
def test_bool_is_rejected_without_invalid_operation(value):
    with pytest.raises(Exception) as excinfo:
        parse_order_volume_ratio(value, PATH)

    assert not isinstance(excinfo.value, decimal.InvalidOperation)


@pytest.mark.parametrize(
    "value",
    [None, "", "abc", [], [0.5], {}, {"value": 0.5}],
)
def test_non_numeric_value_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


# NOT SETTLED: The documentation excludes bools as JSON numbers but does not say whether numeric strings such as "0.5" are accepted; should they be parsed or rejected?
