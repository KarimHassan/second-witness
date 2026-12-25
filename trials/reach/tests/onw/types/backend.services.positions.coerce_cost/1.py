import numpy as np
import pytest

from backend.services.positions import coerce_cost


@pytest.mark.parametrize(
    "value",
    [0, 0.0, -0.0, np.int64(0), np.float64(0.0)],
)
def test_numeric_zero_is_unknown(value):
    # zero means unknown -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", ["0", "0.0", "0.00"])
def test_zero_written_as_text_is_unknown(value):
    # text that reads as 0 is a zero cost -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", [None, "", " ", "   ", "\t"])
def test_blank_is_unknown(value):
    # blank means unknown -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1.0),  # integer 1 as float = 1.0
        (100, 100.0),  # integer 100 as float = 100.0
        (12.5, 12.5),  # already a float = 12.5
        (0.01, 0.01),  # small but nonzero, so known = 0.01
        (1_000_000, 1000000.0),  # integer as float = 1000000.0
    ],
)
def test_positive_number_is_returned_as_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("100", 100.0),  # text "100" = 100.0
        ("12.50", 12.5),  # text "12.50" = 12.5
        ("0.01", 0.01),  # nonzero text = 0.01
    ],
)
def test_numeric_text_is_converted_to_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.int64(25), 25.0),  # NumPy integer 25 = 25.0
        (np.float64(3.75), 3.75),  # NumPy float 3.75 = 3.75
    ],
)
def test_numpy_scalar_is_converted_to_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


# NOT SETTLED: negative cost is not covered by "0/blank"; should a negative value be returned as is, treated as unknown (None), or rejected?
# NOT SETTLED: NaN is a common marker for an empty cell; does it count as "blank" and return None?
