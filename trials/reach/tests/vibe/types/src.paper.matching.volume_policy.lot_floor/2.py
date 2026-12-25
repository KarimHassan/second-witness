import numpy as np
import pytest

from src.paper.matching.volume_policy import lot_floor


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250, 100, 200),      # floor(250 / 100) = 2, 2 * 100 = 200
        (299, 100, 200),      # floor(299 / 100) = 2, 2 * 100 = 200
        (199, 100, 100),      # floor(199 / 100) = 1, 1 * 100 = 100
        (1234, 500, 1000),    # floor(1234 / 500) = 2, 2 * 500 = 1000
        (20, 7, 14),          # floor(20 / 7) = 2, 2 * 7 = 14
        (12345, 1000, 12000), # floor(12345 / 1000) = 12, 12 * 1000 = 12000
    ],
)
def test_floors_down_to_whole_lot(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot",
    [
        (100, 100),   # 1 * 100 = 100
        (500, 100),   # 5 * 100 = 500
        (3000, 1000), # 3 * 1000 = 3000
        (21, 7),      # 3 * 7 = 21
    ],
)
def test_exact_multiple_is_unchanged(qty, lot):
    assert lot_floor(qty, lot) == qty


@pytest.mark.parametrize("qty", [1, 50, 99])
def test_less_than_one_lot_gives_zero(qty):
    # floor(qty / 100) = 0, 0 * 100 = 0
    assert lot_floor(qty, 100) == 0


def test_zero_quantity_gives_zero():
    # floor(0 / 100) * 100 = 0
    assert lot_floor(0, 100) == 0


@pytest.mark.parametrize("qty", [0, 1, 57, 1000])
def test_lot_of_one_keeps_whole_shares(qty):
    # floor(qty / 1) * 1 = qty
    assert lot_floor(qty, 1) == qty


@pytest.mark.parametrize(
    "qty, expected",
    [
        (250.75, 200),  # floor(250.75 / 100) = 2, 2 * 100 = 200
        (199.5, 100),   # floor(199.5 / 100) = 1, 1 * 100 = 100
        (199.999, 100), # floor(1.99999) = 1, 1 * 100 = 100
        (99.999, 0),    # floor(0.99999) = 0, 0 * 100 = 0
        (300.0, 300),   # floor(3.0) = 3, 3 * 100 = 300
    ],
)
def test_fractional_quantity_never_rounds_up(qty, expected):
    assert lot_floor(qty, 100) == expected


@pytest.mark.parametrize(
    "qty",
    [np.int64(250), np.int32(250), np.float64(250.9)],
)
def test_numpy_scalar_quantity(qty):
    # floor(250 / 100) = floor(250.9 / 100) = 2, 2 * 100 = 200
    result = lot_floor(qty, 100)
    assert result == 200
    assert isinstance(result, int)


@pytest.mark.parametrize("qty", [250, 250.5])
def test_returns_int(qty):
    # floor(qty / 100) = 2, 2 * 100 = 200
    result = lot_floor(qty, 100)
    assert isinstance(result, int)
    assert result == 200


def test_large_integer_quantity_never_rounds_up():
    qty = 10**17 - 1
    # floor((10**17 - 1) / 100) = 10**15 - 1, times 100 = 10**17 - 100
    assert lot_floor(qty, 100) == 10**17 - 100


@pytest.mark.parametrize("lot", [1, 7, 100, 1000])
def test_result_is_largest_multiple_not_above_quantity(lot):
    for qty in range(0, 2500, 13):
        result = lot_floor(qty, lot)
        assert result % lot == 0       # whole number of lots
        assert result <= qty           # never rounds up
        assert qty - result < lot      # no whole lot left over


# NOT SETTLED: negative quantities: should -150 with lot 100 give -200 (mathematical floor, never rounds up) or -100 (floor the size of a sell order, toward zero), or is it invalid?
