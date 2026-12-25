import numpy as np
import pytest

from src.quantlib.valuation import contracts
from src.quantlib.valuation.contracts import require_finite


@pytest.mark.parametrize(
    "value, expected",
    [
        (1.5, 1.5),  # finite float, unchanged
        (-2.25, -2.25),  # negative finite float, unchanged
        (0.0, 0.0),  # zero is finite
        (1e308, 1e308),  # large but finite
        (-1e308, -1e308),  # large negative but finite
        (5e-324, 5e-324),  # smallest subnormal is finite
    ],
)
def test_finite_float_is_returned_unchanged(value, expected):
    result = require_finite(value, "revenue", "dcf")
    assert isinstance(result, float)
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
    result = require_finite(value, "revenue", "dcf")
    assert type(result) is float
    assert result == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(2.5), 2.5),  # 2.5 is exact in binary
        (np.float32(0.5), 0.5),  # 0.5 is exact in binary
        (np.int64(42), 42.0),  # 42 as a float is 42.0
    ],
)
def test_numpy_scalar_is_returned_as_float(value, expected):
    result = require_finite(value, "revenue", "dcf")
    assert isinstance(result, float)
    assert result == expected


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
    with pytest.raises(contracts.ValuationError):
        require_finite(value, "revenue", "dcf")


@pytest.mark.parametrize("value", [None, "abc", object()])
def test_non_number_is_refused(value):
    with pytest.raises(contracts.ValuationError):
        require_finite(value, "revenue", "dcf")


def test_error_message_names_field_and_model():
    with pytest.raises(contracts.ValuationError) as excinfo:
        require_finite(float("nan"), "opening_balance_xyz", "model_qrs")
    message = str(excinfo.value)
    assert "opening_balance_xyz" in message
    assert "model_qrs" in message


# NOT SETTLED: numeric strings and booleans (e.g. "1.5", True) could be converted or refused; should they count as finite numbers?
