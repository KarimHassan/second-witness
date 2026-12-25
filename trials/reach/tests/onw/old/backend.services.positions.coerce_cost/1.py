import numpy as np
import pytest

from backend.services.positions import coerce_cost


@pytest.mark.parametrize("value", [0, 0.0, -0.0, np.int64(0), np.float64(0.0)])
def test_numeric_zero_is_unknown(value):
    # zero cost means unknown -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", ["0", "0.0", "0.00"])
def test_string_zero_is_unknown(value):
    # text that reads as 0 is still a zero cost -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", [None, "", "   "])
def test_blank_is_unknown(value):
    # blank means unknown -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1.0),  # 1 -> 1.0
        (150, 150.0),  # 150 -> 150.0
        (12.5, 12.5),  # 12.5 -> 12.5
        (np.int64(42), 42.0),  # 42 -> 42.0
        (np.float64(99.25), 99.25),  # 99.25 -> 99.25
    ],
)
def test_positive_number_is_returned_as_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("150", 150.0),  # "150" -> 150.0
        ("12.5", 12.5),  # "12.5" -> 12.5
        ("0.5", 0.5),  # "0.5" -> 0.5, not zero
    ],
)
def test_numeric_string_is_converted_to_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


def test_small_positive_cost_is_not_treated_as_zero():
    # 0.0001 != 0, so it is a known cost -> 0.0001
    assert coerce_cost(0.0001) == pytest.approx(0.0001)


# NOT SETTLED: negative cost basis (e.g. -5) could be kept as -5.0 or treated as unknown; which should it return?
# NOT SETTLED: formatted text such as "$1,234.50" could be parsed to 1234.5 or rejected; are currency symbols and thousands separators accepted?
