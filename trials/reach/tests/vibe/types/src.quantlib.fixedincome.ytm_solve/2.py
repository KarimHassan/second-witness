import numpy as np
import pytest

from src.quantlib.fixedincome import COMPOUNDING_CONVENTIONS, ytm_solve

CONVENTIONS = sorted(COMPOUNDING_CONVENTIONS, key=str)

# At a zero yield nothing is discounted under any compounding convention, so
# price = face + n_periods * face * coupon_rate / freq.
ZERO_YIELD_CASES = [
    # (price, face, coupon_rate, n_periods, freq)
    (150.0, 100.0, 0.05, 10, 1),   # 100 + 10 * 100*0.05/1 = 150
    (130.0, 100.0, 0.06, 10, 2),   # 100 + 10 * 100*0.06/2 = 130
    (1160.0, 1000.0, 0.08, 8, 4),  # 1000 + 8 * 1000*0.08/4 = 1160
    (124.0, 100.0, 0.12, 24, 12),  # 100 + 24 * 100*0.12/12 = 124
    (100.0, 100.0, 0.0, 5, 1),     # 100 + 5 * 0 = 100
]


@pytest.mark.parametrize("price, face, coupon_rate, n_periods, freq", ZERO_YIELD_CASES)
def test_undiscounted_price_gives_zero_yield_default_compounding(
    price, face, coupon_rate, n_periods, freq
):
    result = ytm_solve(price, face, coupon_rate, n_periods, freq=freq)
    assert result == pytest.approx(0.0, abs=1e-6)  # price equals the sum of cash flows


@pytest.mark.parametrize("compounding", CONVENTIONS)
@pytest.mark.parametrize("price, face, coupon_rate, n_periods, freq", ZERO_YIELD_CASES)
def test_undiscounted_price_gives_zero_yield_every_convention(
    price, face, coupon_rate, n_periods, freq, compounding
):
    result = ytm_solve(
        price, face, coupon_rate, n_periods, freq=freq, compounding=compounding
    )
    assert result == pytest.approx(0.0, abs=1e-6)  # price equals the sum of cash flows


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_price_below_total_cash_flows_gives_positive_yield(compounding):
    # total = 100 + 10 * 2.5 = 125; price 95 < 125, so discounting requires y > 0
    result = ytm_solve(95.0, 100.0, 0.05, 10, freq=2, compounding=compounding)
    assert result > 0.0


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_price_above_total_cash_flows_gives_negative_yield(compounding):
    # total = 100 + 2 * 1 = 102; price 103 > 102, so y < 0
    result = ytm_solve(103.0, 100.0, 0.01, 2, compounding=compounding)
    assert -0.5 < result < 0.0


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_yield_decreases_as_price_rises(compounding):
    yields = [
        ytm_solve(p, 100.0, 0.05, 10, freq=2, compounding=compounding)
        for p in (80.0, 90.0, 100.0, 110.0, 120.0)
    ]
    assert np.all(np.diff(yields) < 0.0)  # price and yield move in opposite directions


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_yield_unchanged_when_price_and_face_scale_together(compounding):
    # all cash flows scale by 10, so 950 on 1000 face matches 95 on 100 face
    small = ytm_solve(95.0, 100.0, 0.05, 10, freq=2, compounding=compounding)
    large = ytm_solve(950.0, 1000.0, 0.05, 10, freq=2, compounding=compounding)
    assert large == pytest.approx(small, abs=1e-6)


def test_return_value_is_float():
    result = ytm_solve(95.0, 100.0, 0.05, 10)
    assert isinstance(result, float)


def test_custom_bracket_containing_solution():
    # 100 + 10 * 5 = 150, so y = 0, which lies inside (-0.1, 0.2)
    result = ytm_solve(150.0, 100.0, 0.05, 10, bracket=(-0.1, 0.2))
    assert result == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("price", [np.nan, np.inf, -np.inf])
def test_non_finite_price_raises(price):
    with pytest.raises(ValueError):
        ytm_solve(price, 100.0, 0.05, 10)


@pytest.mark.parametrize(
    "bracket",
    [(np.nan, 1.0), (-0.5, np.nan), (-np.inf, 1.0), (-0.5, np.inf)],
)
def test_non_finite_bracket_bound_raises(bracket):
    with pytest.raises(ValueError):
        ytm_solve(95.0, 100.0, 0.05, 10, bracket=bracket)


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_price_requiring_yield_below_bracket_raises(compounding):
    # total = 150; price 160 needs y < 0, outside (0.0, 1.0)
    with pytest.raises(ValueError):
        ytm_solve(160.0, 100.0, 0.05, 10, compounding=compounding, bracket=(0.0, 1.0))


@pytest.mark.parametrize("compounding", CONVENTIONS)
def test_price_requiring_yield_above_bracket_raises(compounding):
    # total = 150; price 10 is under 1/10 of it, far beyond what a 1% yield discounts
    with pytest.raises(ValueError):
        ytm_solve(10.0, 100.0, 0.05, 10, compounding=compounding, bracket=(-0.01, 0.01))


# NOT SETTLED: the documentation gives neither the value of DEFAULT_COMPOUNDING nor a discounting formula for each convention, so no nonzero yield is checked numerically; what are they?
