import math

import numpy as np
import pytest

from src.paper.matching.schema import parse_order_volume_ratio

PATH = "order_volume_ratio"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.5, 0.5),  # 1/2, inside (0, 1]
        (0.25, 0.25),  # 1/4, inside (0, 1]
        (0.1, 0.1),  # 1/10, the same float literal is expected back
        (0.999999, 0.999999),  # 1 - 0.000001, just inside the upper bound
        (1e-9, 1e-9),  # 0.000000001 > 0, so inside the open lower bound
        (1.0, 1.0),  # upper bound is included
        (1, 1.0),  # integer 1 is the included upper bound, as a float
    ],
)
def test_valid_ratio_is_returned_as_float(value, expected):
    result = parse_order_volume_ratio(value, PATH)

    assert type(result) is float
    assert result == expected


def test_numpy_float64_is_returned_as_finite_float():
    # np.float64 subclasses float; 3/8 = 0.375
    result = parse_order_volume_ratio(np.float64(0.375), PATH)

    assert isinstance(result, float)
    assert math.isfinite(result)
    assert result == 0.375


@pytest.mark.parametrize("value", [True, False])
def test_bool_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize(
    "value",
    [
        0,  # excluded lower bound
        0.0,  # excluded lower bound
        -1e-9,  # below 0
        -0.5,  # below 0
        -1,  # below 0
        math.nextafter(1.0, 2.0),  # smallest float above 1
        1.000001,  # 1 + 0.000001 > 1
        2,  # 2 > 1
        100,  # a percentage-style value, 100 > 1
    ],
)
def test_out_of_range_is_rejected_not_clamped(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


@pytest.mark.parametrize("value", [None, "abc", [], {}])
def test_non_numeric_is_rejected(value):
    with pytest.raises(Exception):
        parse_order_volume_ratio(value, PATH)


# NOT SETTLED: whether a numeric string such as "0.5" is accepted (only bools are explicitly called non-JSON-numbers), should it be parsed or rejected?
