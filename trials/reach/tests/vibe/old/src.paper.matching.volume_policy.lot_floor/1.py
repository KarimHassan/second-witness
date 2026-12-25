import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from src.paper.matching.volume_policy import lot_floor


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250, 100, 200),  # floor(250/100)=2, 2*100=200
        (299, 100, 200),  # floor(299/100)=2, 2*100=200 (not nearest, 300)
        (201, 100, 200),  # floor(201/100)=2, 2*100=200
        (199, 100, 100),  # floor(199/100)=1, 1*100=100
        (1999, 1000, 1000),  # floor(1999/1000)=1, 1*1000=1000
        (17, 5, 15),  # floor(17/5)=3, 3*5=15
        (1234, 1, 1234),  # floor(1234/1)=1234, 1234*1=1234
    ],
)
def test_integer_quantity_is_floored_to_lot(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (100, 100, 100),  # 1*100=100
        (500, 100, 500),  # 5*100=500
        (3000, 1000, 3000),  # 3*1000=3000
    ],
)
def test_exact_multiple_is_unchanged(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


@pytest.mark.parametrize(
    "qty, lot",
    [
        (0, 100),  # floor(0/100)*100=0
        (1, 100),  # floor(1/100)*100=0
        (99, 100),  # floor(99/100)*100=0
    ],
)
def test_less_than_one_lot_gives_zero(qty, lot):
    assert lot_floor(qty, lot) == 0


@pytest.mark.parametrize(
    "qty, lot, expected",
    [
        (250.75, 100, 200),  # floor(2.5075)=2, 2*100=200
        (199.999, 100, 100),  # floor(1.99999)=1, 1*100=100
        (99.9999, 100, 0),  # floor(0.999999)=0, 0*100=0
        (10.9, 1, 10),  # floor(10.9)=10, 10*1=10
        (300.0, 100, 300),  # 3*100=300
    ],
)
def test_float_quantity_never_rounds_up(qty, lot, expected):
    assert lot_floor(qty, lot) == expected


def test_float_just_below_lot_boundary_is_not_rounded_up():
    qty = math.nextafter(300.0, 0.0)  # slightly less than 300
    assert lot_floor(qty, 100) == 200  # 2*100=200


def test_decimal_quantity_is_floored():
    assert lot_floor(Decimal("250.5"), 100) == 200  # floor(2.505)=2, 2*100=200


def test_fraction_quantity_is_floored():
    assert lot_floor(Fraction(599, 2), 100) == 200  # 299.5 -> 2*100=200


@pytest.mark.parametrize(
    "qty",
    [
        np.int32(250),  # 2*100=200
        np.int64(250),  # 2*100=200
        np.float64(250.9),  # 2*100=200
    ],
)
def test_numpy_scalar_quantity_is_floored(qty):
    assert lot_floor(qty, 100) == 200


@pytest.mark.parametrize("qty", [250, 250.9, np.int64(250), Decimal("250.9")])
def test_return_type_is_int(qty):
    result = lot_floor(qty, 100)
    assert isinstance(result, int)
    assert result == 200  # 2*100=200


def test_large_integer_keeps_full_precision():
    qty = 10**18 + 199
    # floor((10**18+199)/100) = 10**16+1, times 100 = 10**18+100
    assert lot_floor(qty, 100) == 10**18 + 100


def test_result_is_largest_whole_lot_not_above_quantity():
    rng = np.random.default_rng(12345)
    for _ in range(500):
        qty = int(rng.integers(0, 10**9))
        lot = int(rng.integers(1, 5000))
        result = lot_floor(qty, lot)
        assert result % lot == 0  # whole number of lots
        assert result <= qty  # never rounds up
        assert qty - result < lot  # no further whole lot fits


# NOT SETTLED: negative quantities: should -150 with lot 100 give -200 (mathematical floor), -100 (floor the size, keep the sign), 0, or be rejected?
