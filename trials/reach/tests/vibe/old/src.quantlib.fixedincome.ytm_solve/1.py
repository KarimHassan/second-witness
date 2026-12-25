import numpy as np
import pytest

from src.quantlib.fixedincome import COMPOUNDING_CONVENTIONS, ytm_solve

CONVENTIONS = list(COMPOUNDING_CONVENTIONS)


# At zero yield nothing is discounted, so under any compounding convention:
# price = face + n_periods * face * coupon_rate / freq
@pytest.mark.parametrize("compounding", CONVENTIONS)
@pytest.mark.parametrize(
    "price, face, coupon_rate, n_periods, freq",
    [
        (115.0, 100.0, 0.05, 3, 1),     # 100 + 3 * 100*0.05/1 = 115
        (112.0, 100.0, 0.06, 4, 2),     # 100 + 4 * 100*0.06/2 = 112
        (1040.0, 1000.0, 0.08, 2, 4),   # 1000 + 2 * 1000*0.08/4 = 1040
        (100.0, 100.0, 0.0, 5, 1),      # 100 + 5 * 0 = 100
    ],
)
def test_undiscounted_price_gives_zero_yield(
    compounding, price, face, coupon_rate, n_periods, freq
):
    result = ytm_solve(price, face, coupon_rate, n_periods, freq=freq, compounding=compounding)
    assert result == pytest.approx(0.0, abs=1e-6)  # expected yield = 0


def test_default_compounding_gives_zero_yield_for_undiscounted_price():
    # 100 + 3 * 100*0.05 = 115, so yield = 0
    assert ytm_solve(115.0, 100.0, 0.05, 3) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_price_above_undiscounted_sum_gives_negative_yield(compounding):
    # 116 > 100 + 3*5 = 115, so the yield must be < 0
    result = ytm_solve(116.0, 100.0, 0.05, 3, compounding=compounding)
    assert -0.5 < result < 0.0


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_price_below_undiscounted_sum_gives_positive_yield(compounding):
    # 100 < 115, so the yield must be > 0
    result = ytm_solve(100.0, 100.0, 0.05, 3, compounding=compounding)
    assert 0.0 < result < 10.0


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_yield_decreases_as_price_increases(compounding):
    yields = [
        ytm_solve(p, 100.0, 0.05, 6, freq=2, compounding=compounding)
        for p in (90.0, 95.0, 100.0, 105.0, 110.0)
    ]
    assert np.all(np.diff(yields) < 0)


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_scaling_price_and_face_leaves_yield_unchanged(compounding):
    # coupons are proportional to face, so (95, 100) and (950, 1000) share a yield
    small = ytm_solve(95.0, 100.0, 0.05, 6, freq=2, compounding=compounding)
    large = ytm_solve(950.0, 1000.0, 0.05, 6, freq=2, compounding=compounding)
    assert large == pytest.approx(small, abs=1e-7)


def test_yield_does_not_depend_on_which_enclosing_bracket_is_used():
    # price 95 < 115 gives a positive yield well below 1.0
    default = ytm_solve(95.0, 100.0, 0.05, 3)
    narrow = ytm_solve(95.0, 100.0, 0.05, 3, bracket=(0.0, 1.0))
    assert narrow == pytest.approx(default, abs=1e-7)


@pytest.mark.parametrize("compounding", CONVENTIONS)
@pytest.mark.parametrize(
    "price, bracket",
    [
        (115.0, (0.01, 1.0)),    # root is 0, below the bracket
        (100.0, (-0.5, -0.01)),  # root is positive, above the bracket
    ],
)
def test_root_outside_custom_bracket_raises(compounding, price, bracket):
    with pytest.raises(ValueError):
        ytm_solve(price, 100.0, 0.05, 3, compounding=compounding, bracket=bracket)


@pytest.mark.parametrize(
    "price",
    [
        1000.0,  # one-period zero: periodic y = 100/1000 - 1 = -0.9; continuous ln(0.1) = -2.30; both < -0.5
        1e-6,    # periodic y = 1e8 - 1; continuous ln(1e8) = 18.4; both > 10
    ],
)
def test_price_unreachable_in_default_bracket_raises(price):
    with pytest.raises(ValueError):
        ytm_solve(price, 100.0, 0.0, 1)


@pytest.mark.parametrize("price", [np.nan, np.inf, -np.inf])
def test_non_finite_price_raises(price):
    with pytest.raises(ValueError):
        ytm_solve(price, 100.0, 0.05, 3)


@pytest.mark.parametrize(
    "bracket",
    [(np.nan, 10.0), (-0.5, np.nan), (-np.inf, 10.0), (-0.5, np.inf)],
)
def test_non_finite_bracket_bound_raises(bracket):
    with pytest.raises(ValueError):
        ytm_solve(100.0, 100.0, 0.05, 3, bracket=bracket)


# NOT SETTLED: the default compounding and each convention's discount formula are not given, so no nonzero yield value is checked; which is the default, and how does each convention discount a cash flow at a given freq?
