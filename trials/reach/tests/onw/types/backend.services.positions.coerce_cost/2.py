import numpy as np
import pytest

from backend.services.positions import coerce_cost


@pytest.mark.parametrize("value", [None, "", "   "])
def test_blank_is_unknown(value):
    # blank means unknown -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", [0, 0.0, "0", "0.0", np.float64(0.0), np.int64(0)])
def test_zero_is_unknown(value):
    # 0 means unknown -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1.0),  # integer 1 as float = 1.0
        (150, 150.0),  # integer 150 as float = 150.0
        (12.5, 12.5),  # known cost, unchanged
        (0.01, 0.01),  # small but nonzero, so known
        (1_000_000, 1000000.0),  # large integer as float
    ],
)
def test_nonzero_number_is_returned_as_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("150", 150.0),  # "150" parsed = 150.0
        ("12.5", 12.5),  # "12.5" parsed = 12.5
        ("0.01", 0.01),  # nonzero, so known
    ],
)
def test_numeric_string_is_converted_to_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(42.25), 42.25),  # same value, 42.25
        (np.int64(7), 7.0),  # 7 as float = 7.0
    ],
)
def test_numpy_scalar_is_converted_to_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


# NOT SETTLED: negative cost basis: should a value such as -5 be returned as -5.0, treated as unknown (None), or rejected?
# NOT SETTLED: formatted text such as "$1,234.50": should it be parsed as 1234.5, treated as unknown, or rejected?
