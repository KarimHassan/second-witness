import numpy as np
import pytest

from src.paper.matching.volume_policy import lot_floor


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250, 100, 200),      # 250 // 100 = 2; 2 * 100 = 200
        (299, 100, 200),      # 299 // 100 = 2; 2 * 100 = 200 (not up to 300)
        (101, 100, 100),      # 101 // 100 = 1; 1 * 100 = 100
        (1999, 1000, 1000),   # 1999 // 1000 = 1; 1 * 1000 = 1000
        (23, 5, 20),          # 23 // 5 = 4; 4 * 5 = 20
        (12345, 200, 12200),  # 12345 // 200 = 61; 61 * 200 = 12200
    ],
)
def test_floors_down_to_whole_lot(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (100, 100, 100),  # 1 * 100 = 100
        (500, 100, 500),  # 5 * 100 = 500
        (3000, 1000, 3000),  # 3 * 1000 = 3000
    ],
)
def test_exact_multiple_is_unchanged(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (99, 100, 0),  # 99 // 100 = 0; 0 * 100 = 0
        (1, 100, 0),   # 1 // 100 = 0; 0 * 100 = 0
        (0, 100, 0),   # 0 // 100 = 0; 0 * 100 = 0
    ],
)
def test_less_than_one_lot_gives_zero(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


def test_lot_of_one_keeps_whole_shares():
    # 737 // 1 = 737; 737 * 1 = 737
    assert lot_floor(737, 1) == 737


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250.75, 100, 200),  # floor(250.75 / 100) = 2; 2 * 100 = 200
        (199.99, 100, 100),  # floor(199.99 / 100) = 1; 1 * 100 = 100
        (99.999, 100, 0),    # floor(99.999 / 100) = 0; 0 * 100 = 0
        (7.9, 1, 7),         # floor(7.9 / 1) = 7; 7 * 1 = 7
    ],
)
def test_fractional_quantity_never_rounds_up(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty",
    [
        np.int32(250),    # floor(250 / 100) * 100 = 200
        np.int64(250),    # floor(250 / 100) * 100 = 200
        np.float64(250.5),  # floor(250.5 / 100) * 100 = 200
    ],
)
def test_numpy_quantities(qty):
    result = lot_floor(qty, 100)
    assert result == 200
    assert isinstance(result, int)


@pytest.mark.parametrize("qty", [250, 250.0, 99.5])
def test_returns_int(qty):
    assert isinstance(lot_floor(qty, 100), int)


def test_large_integer_quantity_is_not_rounded_up():
    # (10**18 - 1) // 100 = 10**16 - 1; times 100 = 10**18 - 100
    assert lot_floor(10**18 - 1, 100) == 10**18 - 100


def test_result_properties_over_range():
    lot = 100
    for qty in range(0, 1001):
        result = lot_floor(qty, lot)
        assert result % lot == 0  # whole number of lots
        assert result <= qty      # never rounds up
        assert qty - result < lot  # largest such multiple

# NOT SETTLED: negative quantities (e.g. -150 with lot 100): should the result be -200 (toward negative infinity) or -100 (magnitude floored, for sells), or are negatives not allowed?
