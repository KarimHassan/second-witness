import math
from decimal import InvalidOperation

import numpy as np
import pytest

from src.paper.matching.schema import parse_order_volume_ratio

PATH = "order_volume_ratio"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.5, 0.5),  # 0 < 0.5 <= 1, returned unchanged
        (0.1, 0.1),  # 0 < 0.1 <= 1, returned unchanged
        (0.25, 0.25),  # 1/4 = 0.25
        (0.999999, 0.999999),  # just below 1, returned unchanged
        (1e-12, 1e-12),  # positive, so inside the open lower bound
        (1.0, 1.0),  # the upper bound is included
        (1, 1.0),  # JSON integer 1 as a float is 1.0
    ],
)
def test_valid_ratio_is_returned_as_float(value, expected):
    result = parse_order_volume_ratio(value, PATH)

    assert type(result) is float
    assert result == expected


def test_smallest_step_above_zero_is_accepted():
    value = float(np.nextafter(0.0, 1.0))  # smallest float > 0

    result = parse_order_volume_ratio(value, PATH)

    assert result == value
    assert result > 0.0  # must not be rounded or clamped to 0


@pytest.mark.parametrize(
    "value",
    [
        0,  # excluded lower bound
        0.0,  # excluded lower bound
        -0.0,  # equal to 0, so not > 0
        -1e-12,  # < 0
        -0.5,  # < 0
        -1,  # < 0
        float(np.nextafter(1.0, 2.0)),  # smallest float > 1
        1.000001,  # 1 + 1e-6 > 1
        2,  # > 1
        100.0,  # > 1; a percentage is not rescaled
    ],
)
def test_out_of_range_value_is_rejected_not_clamped(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_value_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [True, False])
def test_bool_is_rejected_without_invalid_operation(value):
    with pytest.raises(Exception) as excinfo:
        parse_order_volume_ratio(value, PATH)

    assert not isinstance(excinfo.value, InvalidOperation)


# NOT SETTLED: whether a numeric string such as "0.5" is accepted, since only bools are explicitly called non-numbers; should strings be parsed or rejected?
