import numpy as np
import pytest

from src.quantlib.fixedincome import COMPOUNDING_CONVENTIONS, ytm_solve

# At a yield of 0 every discount factor is 1 under any compounding, so
# price = face + n_periods * face * coupon_rate / freq.
ZERO_YIELD_CASES = [
    # 100 + 10 * 100 * 0.05 / 1 = 150
    (150.0, 100.0, 0.05, 10, 1),
    # 100 + 10 * 100 * 0.06 / 2 = 130
    (130.0, 100.0, 0.06, 10, 2),
    # 1000 + 8 * 1000 * 0.08 / 4 = 1160
    (1160.0, 1000.0, 0.08, 8, 4),
    # 100 + 24 * 100 * 0.12 / 12 = 124
    (124.0, 100.0, 0.12, 24, 12),
    # zero coupon: 100 + 0 = 100
    (100.0, 100.0, 0.0, 5, 1),
]


@pytest.mark.parametrize("price,face,coupon,n,freq", ZERO_YIELD_CASES)
def test_undiscounted_price_gives_zero_yield_by_default(price, face, coupon, n, freq):
    result = ytm_solve(price, face, coupon, n, freq=freq)
    assert result == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("compounding", list(COMPOUNDING_CONVENTIONS))
@pytest.mark.parametrize("price,face,coupon,n,freq", ZERO_YIELD_CASES)
def test_undiscounted_price_gives_zero_yield_each_convention(
    price, face, coupon, n, freq, compounding
):
    result = ytm_solve(price, face, coupon, n, freq=freq, compounding=compounding)
    assert result == pytest.approx(0.0, abs=1e-6)


def test_returns_float():
    # 100 + 10 * 100 * 0.05 = 150, so the yield is 0
    assert isinstance(ytm_solve(150.0, 100.0, 0.05, 10), float)


def test_price_below_undiscounted_sum_gives_positive_yield():
    # undiscounted sum = 100 + 10 * 5 = 150; 90 < 150 needs discounting
    assert ytm_solve(90.0, 100.0, 0.05, 10) > 0.0


def test_price_above_undiscounted_sum_gives_negative_yield():
    # undiscounted sum = 150; 160 > 150 needs a yield below 0
    result = ytm_solve(160.0, 100.0, 0.05, 10)
    assert -0.5 < result < 0.0


def test_yield_falls_as_price_rises():
    # all cash flows are positive, so price decreases with yield
    yields = [ytm_solve(p, 100.0, 0.05, 10, freq=2) for p in (80.0, 95.0, 110.0, 120.0)]
    assert np.all(np.diff(yields) < 0.0)


def test_scaling_price_and_face_leaves_yield_unchanged():
    # coupons are proportional to face: (950, 1000) is 10 * (95, 100)
    small = ytm_solve(95.0, 100.0, 0.05, 10, freq=2)
    large = ytm_solve(950.0, 1000.0, 0.05, 10, freq=2)
    assert large == pytest.approx(small, abs=1e-6)


def test_custom_bracket_containing_root():
    # 100 + 10 * 5 = 150, root at 0 lies inside (-0.1, 0.2)
    result = ytm_solve(150.0, 100.0, 0.05, 10, bracket=(-0.1, 0.2))
    assert result == pytest.approx(0.0, abs=1e-6)


def test_price_requiring_yield_below_bracket_raises():
    # 160 > 150 needs a negative yield, outside (0.01, 0.2)
    with pytest.raises(ValueError):
        ytm_solve(160.0, 100.0, 0.05, 10, bracket=(0.01, 0.2))


def test_price_requiring_yield_above_bracket_raises():
    # 90 < 150 needs a positive yield, outside (-0.2, -0.01)
    with pytest.raises(ValueError):
        ytm_solve(90.0, 100.0, 0.05, 10, bracket=(-0.2, -0.01))


def test_negative_price_is_unreachable():
    # positive cash flows cannot have a negative present value
    with pytest.raises(ValueError):
        ytm_solve(-10.0, 100.0, 0.05, 10)


@pytest.mark.parametrize("price", [np.nan, np.inf, -np.inf])
def test_non_finite_price_raises(price):
    with pytest.raises(ValueError):
        ytm_solve(price, 100.0, 0.05, 10)


@pytest.mark.parametrize(
    "bracket",
    [(np.nan, 1.0), (-0.5, np.nan), (-np.inf, 1.0), (-0.5, np.inf)],
)
def test_non_finite_bracket_raises(bracket):
    with pytest.raises(ValueError):
        ytm_solve(100.0, 100.0, 0.05, 10, bracket=bracket)


# NOT SETTLED: the default compounding and each convention's discount formula are not given, so no nonzero yield value is tested; what are they, and is the annual yield nominal or effective under each?
