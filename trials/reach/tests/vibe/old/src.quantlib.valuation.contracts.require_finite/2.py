import math

import numpy as np
import pytest

from src.quantlib.valuation.contracts import require_finite


def _assert_valuation_error(value, name="revenue", model="DCF"):
    with pytest.raises(Exception) as excinfo:
        require_finite(value, name, model)
    assert type(excinfo.value).__name__ == "ValuationError"
    return excinfo.value


@pytest.mark.parametrize(
    "value, expected",
    [
        (1.5, 1.5),  # finite, returned unchanged
        (-273.25, -273.25),  # negative values are finite
        (0.0, 0.0),  # zero is finite
        (1e308, 1e308),  # very large but finite
        (-1e308, -1e308),  # very large negative but finite
        (5e-324, 5e-324),  # smallest subnormal is finite
    ],
)
def test_finite_float_is_returned_unchanged(value, expected):
    result = require_finite(value, "revenue", "DCF")
    assert type(result) is float
    assert result == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (7, 7.0),  # int 7 as a float is 7.0
        (-3, -3.0),  # int -3 as a float is -3.0
        (0, 0.0),  # int 0 as a float is 0.0
    ],
)
def test_int_is_returned_as_float(value, expected):
    result = require_finite(value, "revenue", "DCF")
    assert type(result) is float
    assert result == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(2.5), 2.5),  # 2.5 is unchanged
        (np.float32(0.25), 0.25),  # 1/4 is exact in float32
        (np.int64(12), 12.0),  # 12 as a float is 12.0
    ],
)
def test_numpy_scalar_is_returned_as_float(value, expected):
    result = require_finite(value, "revenue", "DCF")
    assert isinstance(result, float)
    assert result == expected


@pytest.mark.parametrize(
    "value",
    [
        math.nan,
        math.inf,
        -math.inf,
        np.float64("nan"),
        np.float64("inf"),
        np.float64("-inf"),
        np.float32("nan"),
        np.float32("inf"),
    ],
)
def test_non_finite_value_is_refused(value):
    _assert_valuation_error(value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_error_message_identifies_field_and_model(value):
    error = _assert_valuation_error(value, name="opening_balance_xyz", model="ResidualIncomeQrs")
    message = str(error)
    assert "opening_balance_xyz" in message
    assert "ResidualIncomeQrs" in message
