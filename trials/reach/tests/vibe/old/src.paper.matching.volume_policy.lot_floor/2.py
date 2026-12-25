import numpy as np
import pytest

from src.paper.matching.volume_policy import lot_floor


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250, 100, 200),     # 250 // 100 = 2, 2 * 100 = 200
        (299, 100, 200),     # 299 // 100 = 2, 2 * 100 = 200 (not 300)
        (201, 100, 200),     # 201 // 100 = 2, 2 * 100 = 200
        (1999, 1000, 1000),  # 1999 // 1000 = 1, 1 * 1000 = 1000
        (17, 5, 15),         # 17 // 5 = 3, 3 * 5 = 15
        (1234, 1, 1234),     # 1234 // 1 = 1234, 1234 * 1 = 1234
    ],
)
def test_floors_to_whole_lot(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (100, 100, 100),    # 1 * 100 = 100
        (500, 100, 500),    # 5 * 100 = 500
        (3000, 1000, 3000), # 3 * 1000 = 3000
    ],
)
def test_exact_multiple_is_unchanged(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot",
    [
        (0, 100),   # 0 // 100 = 0, 0 * 100 = 0
        (1, 100),   # 1 // 100 = 0, 0 * 100 = 0
        (99, 100),  # 99 // 100 = 0, 0 * 100 = 0
    ],
)
def test_less_than_one_lot_gives_zero(qty, lot):
    assert lot_floor(qty, lot) == 0


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250.75, 100, 200),      # floor(2.5075) = 2, 2 * 100 = 200
        (299.999999, 100, 200),  # floor(2.99999999) = 2, 2 * 100 = 200
        (99.999999, 100, 0),     # floor(0.99999999) = 0, 0 * 100 = 0
        (10.9, 1, 10),           # floor(10.9) = 10, 10 * 1 = 10
    ],
)
def test_fractional_quantity_never_rounds_up(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


def test_large_integer_quantity_never_rounds_up():
    # (10**18 - 1) // 100 = 10**16 - 1, times 100 = 10**18 - 100
    assert lot_floor(10**18 - 1, 100) == 10**18 - 100


@pytest.mark.parametrize("qty", [np.int64(250), np.float64(250.5)])
def test_numpy_scalar_quantity(qty):
    # floor(250 / 100) = floor(250.5 / 100) = 2, 2 * 100 = 200
    assert lot_floor(qty, 100) == 200


@pytest.mark.parametrize("qty", [250, 250.5])
def test_returns_int(qty):
    result = lot_floor(qty, 100)
    assert isinstance(result, int)
    assert result == 200  # 2 * 100 = 200


def test_result_is_largest_whole_lot_not_above_quantity():
    lot = 100
    for qty in range(0, 1001):
        result = lot_floor(qty, lot)
        assert result % lot == 0
        assert result <= qty
        assert qty - result < lot


# NOT SETTLED: negative quantities (e.g. -150 with lot 100) could floor to -200 or truncate toward zero to -100; are sells passed as signed quantities, and does "never rounds up" refer to the signed value or its magnitude?
