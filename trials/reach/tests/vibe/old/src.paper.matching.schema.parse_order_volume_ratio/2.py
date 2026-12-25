import math

import numpy as np
import pytest

from src.paper.matching.schema import parse_order_volume_ratio

PATH = "order_volume_ratio"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.5, 0.5),  # 1/2 lies in (0, 1], returned unchanged
        (0.1, 0.1),  # 1/10 lies in (0, 1], returned unchanged
        (0.25, 0.25),  # 1/4 lies in (0, 1], returned unchanged
        (0.999999, 0.999999),  # 1 - 0.000001, inside the range
        (1e-12, 1e-12),  # 10^-12 > 0, inside the range
        (1.0, 1.0),  # upper bound is included
        (1, 1.0),  # integer 1 as a float is 1.0
    ],
)
def test_in_range_number_is_returned_as_float(value, expected):
    result = parse_order_volume_ratio(value, PATH)

    assert type(result) is float
    assert result == expected


def test_numpy_float64_in_range_is_returned_as_finite_float():
    result = parse_order_volume_ratio(np.float64(0.75), PATH)

    assert isinstance(result, float)
    assert math.isfinite(result)
    assert result == 0.75  # 3/4, exactly representable


@pytest.mark.parametrize(
    "value",
    [
        0,  # lower bound is excluded
        0.0,  # lower bound is excluded
        -0.0,  # equal to 0, so excluded
        -1e-12,  # -10^-12 < 0
        -0.5,  # below 0
        -1,  # below 0
        1.0000000000000002,  # 1 + 2^-52, the next float above 1
        1.5,  # above 1
        2,  # above 1
        100,  # above 1, must not be read as a percentage or clamped
    ],
)
def test_out_of_range_value_is_rejected_not_clamped(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_value_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [True, False])
def test_bool_is_rejected_without_invalid_operation(value):
    from decimal import InvalidOperation

    with pytest.raises(Exception) as excinfo:
        parse_order_volume_ratio(value, PATH)

    assert not isinstance(excinfo.value, InvalidOperation)


# NOT SETTLED: whether a numeric string such as "0.5" is accepted or rejected, since only bools are said not to be JSON numbers; should strings be parsed or treated as contract violations?
