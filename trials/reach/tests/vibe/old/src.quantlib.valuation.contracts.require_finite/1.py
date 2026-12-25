import numpy as np
import pytest

from src.quantlib.valuation.contracts import ValuationError, require_finite


def _check(value, expected):
    result = require_finite(value, "revenue", "dcf")
    assert isinstance(result, float)
    assert result == expected


def test_positive_float_is_returned_unchanged():
    # value as a float: 123.456 -> 123.456
    _check(123.456, 123.456)


def test_negative_float_is_returned_unchanged():
    # finite, so returned as is: -0.25 -> -0.25
    _check(-0.25, -0.25)


def test_zero_is_finite():
    # 0.0 is a finite number -> 0.0
    _check(0.0, 0.0)


def test_int_is_returned_as_float():
    # float(7) = 7.0
    _check(7, 7.0)


def test_very_large_finite_value_is_accepted():
    # 1e308 is below the double maximum (about 1.797e308), so it is finite
    _check(1e308, 1e308)


def test_very_small_finite_value_is_accepted():
    # 1e-300 is finite and must not be rounded to zero
    _check(1e-300, 1e-300)


def test_numpy_float64_is_returned_as_float():
    # float(np.float64(2.5)) = 2.5
    _check(np.float64(2.5), 2.5)


def test_numpy_float32_is_returned_as_float():
    # 1.5 = 1 + 1/2 is exact in float32, so float(...) = 1.5
    _check(np.float32(1.5), 1.5)


def test_numpy_int64_is_returned_as_float():
    # float(np.int64(-42)) = -42.0
    _check(np.int64(-42), -42.0)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
        np.float32("nan"),
        np.float32("inf"),
    ],
)
def test_non_finite_value_is_refused(value):
    # NaN and either infinity are not finite numbers -> ValuationError
    with pytest.raises(ValuationError):
        require_finite(value, "revenue", "dcf")


def test_none_is_refused():
    # None is not a finite number -> ValuationError
    with pytest.raises(ValuationError):
        require_finite(None, "revenue", "dcf")


def test_error_message_names_field_and_model():
    # both strings are documented as being for the error message
    with pytest.raises(ValuationError) as excinfo:
        require_finite(float("nan"), "opening_balance_xyz", "model_abc")
    message = str(excinfo.value)
    assert "opening_balance_xyz" in message
    assert "model_abc" in message
