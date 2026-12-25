import numpy as np
import pytest

from src.quantlib.valuation import contracts
from src.quantlib.valuation.contracts import require_finite


@pytest.mark.parametrize(
    "value, expected",
    [
        (1.5, 1.5),  # a finite float is returned as itself
        (-273.25, -273.25),  # negative values are finite
        (0.0, 0.0),  # zero is finite
        (1e300, 1e300),  # large but finite
        (-1e300, -1e300),  # large negative but finite
        (1e-300, 1e-300),  # tiny but finite
    ],
)
def test_finite_float_is_returned_unchanged(value, expected):
    result = require_finite(value, "revenue", "DCF")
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
    result = require_finite(value, "revenue", "DCF")
    assert type(result) is float
    assert result == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(2.5), 2.5),  # 2.5 is exact in binary
        (np.float32(0.25), 0.25),  # 0.25 = 2**-2, exact in float32
        (np.int64(12), 12.0),  # integer 12 as a float is 12.0
    ],
)
def test_numpy_scalar_is_returned_as_float(value, expected):
    result = require_finite(value, "revenue", "DCF")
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
        require_finite(value, "revenue", "DCF")


@pytest.mark.parametrize("value", [None, "not a number"])
def test_non_number_is_refused(value):
    with pytest.raises(contracts.ValuationError):
        require_finite(value, "revenue", "DCF")


def test_error_message_names_field_and_model():
    with pytest.raises(contracts.ValuationError) as excinfo:
        require_finite(float("nan"), "opening_book_value", "ResidualIncomeModel")
    message = str(excinfo.value)
    assert "opening_book_value" in message
    assert "ResidualIncomeModel" in message
