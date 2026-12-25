import numpy as np
import pytest

from backend.services.positions import coerce_cost


@pytest.mark.parametrize("value", [0, 0.0, -0.0, np.int64(0), np.float64(0.0)])
def test_numeric_zero_is_unknown(value):
    # cost 0 means "unknown" -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", ["0", "0.0", "0.00"])
def test_zero_text_is_unknown(value):
    # text denoting 0 is a zero cost -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize("value", [None, "", " ", "   "])
def test_blank_is_unknown(value):
    # blank means "unknown" -> None
    assert coerce_cost(value) is None


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1.0),  # 1 -> 1.0
        (150, 150.0),  # 150 -> 150.0
        (12.5, 12.5),  # 12.5 -> 12.5
        (0.0001, 0.0001),  # small but nonzero, so it is a known cost
        (1234567.89, 1234567.89),  # large cost is unchanged
        (np.int64(42), 42.0),  # 42 -> 42.0
        (np.float64(99.25), 99.25),  # 99.25 -> 99.25
    ],
)
def test_nonzero_number_is_returned_as_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("150", 150.0),  # "150" -> 150.0
        ("12.5", 12.5),  # "12.5" -> 12.5
        ("0.5", 0.5),  # leading zero does not make the value zero
    ],
)
def test_numeric_text_is_returned_as_float(value, expected):
    result = coerce_cost(value)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=1e-12, abs=0)


# NOT SETTLED: negative costs are not covered by "0/blank"; should a negative value be returned as is, treated as unknown (None), or rejected?
# NOT SETTLED: it is not said whether NaN or formatted text such as "$1,234.50" is accepted; should NaN count as blank, and should currency symbols and thousands separators be parsed?
