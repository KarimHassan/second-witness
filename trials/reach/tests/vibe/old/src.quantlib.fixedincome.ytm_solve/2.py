import inspect
import math

import numpy as np
import pytest

from src.quantlib import fixedincome as fi
from src.quantlib.fixedincome import ytm_solve


def _price(y, face, coupon_rate, n_periods, freq, compounding):
    """Call bond_price, finding its yield argument without assuming its name."""
    params = inspect.signature(fi.bond_price).parameters
    known = {
        "face": face,
        "coupon_rate": coupon_rate,
        "n_periods": n_periods,
        "freq": freq,
        "compounding": compounding,
    }
    kwargs = {k: v for k, v in known.items() if k in params}
    unknown = [
        name for name, p in params.items()
        if name not in known and p.default is inspect.Parameter.empty
    ]
    assert len(unknown) == 1, f"cannot identify the yield argument: {unknown}"
    kwargs[unknown[0]] = y
    return float(fi.bond_price(**kwargs))


@pytest.mark.parametrize("compounding", list(fi.COMPOUNDING_CONVENTIONS))
@pytest.mark.parametrize("freq", [1, 2, 4])
@pytest.mark.parametrize("y", [-0.02, 0.0, 0.05, 0.20])
def test_recovers_yield_used_by_bond_price(compounding, freq, y):
    price = _price(y, 100.0, 0.06, 8, freq, compounding)
    result = ytm_solve(price, 100.0, 0.06, 8, freq=freq, compounding=compounding)
    # expected: y, because ytm_solve is documented as the inverse of bond_price
    assert result == pytest.approx(y, abs=1e-6)


@pytest.mark.parametrize("compounding", list(fi.COMPOUNDING_CONVENTIONS))
@pytest.mark.parametrize(
    "coupon_rate, n_periods, freq, price",
    [
        (0.06, 4, 2, 112.0),  # 100 + 4 * (100 * 0.06 / 2) = 112
        (0.05, 10, 1, 150.0),  # 100 + 10 * (100 * 0.05 / 1) = 150
        (0.08, 12, 4, 124.0),  # 100 + 12 * (100 * 0.08 / 4) = 124
        (0.0, 5, 1, 100.0),  # 100 + 5 * 0 = 100
    ],
)
def test_undiscounted_cashflow_price_gives_zero_yield(
    compounding, coupon_rate, n_periods, freq, price
):
    result = ytm_solve(
        price, 100.0, coupon_rate, n_periods, freq=freq, compounding=compounding
    )
    # expected: 0, since price equals the plain sum of the cash flows
    assert result == pytest.approx(0.0, abs=1e-8)


def test_price_above_cashflow_sum_gives_negative_yield():
    # cash flows: 100 + 4 * 3 = 112; paying 115 > 112 means yield < 0
    assert ytm_solve(115.0, 100.0, 0.06, 4, freq=2) < 0.0


def test_price_below_cashflow_sum_gives_positive_yield():
    # cash flows: 100 + 4 * 3 = 112; paying 100 < 112 means yield > 0
    assert ytm_solve(100.0, 100.0, 0.06, 4, freq=2) > 0.0


def test_yield_decreases_as_price_increases():
    yields = [ytm_solve(p, 100.0, 0.05, 10) for p in (80.0, 90.0, 100.0, 110.0)]
    # higher price for identical cash flows means lower yield
    assert np.all(np.diff(yields) < 0)


def test_scaling_price_and_face_leaves_yield_unchanged():
    small = ytm_solve(95.0, 100.0, 0.05, 6, freq=2)
    large = ytm_solve(950.0, 1000.0, 0.05, 6, freq=2)
    # cash flows and price both scale by 10, so the yield is identical
    assert large == pytest.approx(small, abs=1e-8)


def test_returns_finite_float():
    result = ytm_solve(95.0, 100.0, 0.05, 6)
    assert isinstance(result, float)
    assert math.isfinite(result)


def test_default_freq_is_one():
    # documented signature: freq=1
    assert ytm_solve(95.0, 100.0, 0.05, 6) == pytest.approx(
        ytm_solve(95.0, 100.0, 0.05, 6, freq=1), abs=1e-10
    )


def test_default_compounding_is_module_default():
    # documented signature: compounding=DEFAULT_COMPOUNDING
    assert ytm_solve(95.0, 100.0, 0.05, 6, freq=2) == pytest.approx(
        ytm_solve(
            95.0, 100.0, 0.05, 6, freq=2, compounding=fi.DEFAULT_COMPOUNDING
        ),
        abs=1e-10,
    )


@pytest.mark.parametrize("price", [np.nan, np.inf, -np.inf])
def test_non_finite_price_raises(price):
    with pytest.raises(ValueError):
        ytm_solve(price, 100.0, 0.05, 6)


@pytest.mark.parametrize(
    "bracket",
    [(np.nan, 1.0), (-0.5, np.nan), (-np.inf, 1.0), (-0.5, np.inf)],
)
def test_non_finite_bracket_raises(bracket):
    with pytest.raises(ValueError):
        ytm_solve(95.0, 100.0, 0.05, 6, bracket=bracket)


def test_price_needing_negative_yield_outside_bracket_raises():
    # cash flows: 100 + 6 * 5 = 130; price 140 needs yield < 0, below low = 0.01
    with pytest.raises(ValueError):
        ytm_solve(140.0, 100.0, 0.05, 6, bracket=(0.01, 1.0))


def test_price_needing_high_yield_outside_bracket_raises():
    # zero coupon, 10 annual periods: at 1% the price is about 90,
    # so a price of 20 needs a yield far above high = 0.01
    with pytest.raises(ValueError):
        ytm_solve(20.0, 100.0, 0.0, 10, bracket=(-0.01, 0.01))


def test_negative_price_is_unreachable():
    # all cash flows are positive, so no yield gives a negative price
    with pytest.raises(ValueError):
        ytm_solve(-10.0, 100.0, 0.05, 6)


# NOT SETTLED: the compounding names, their discounting formulas and the default are not given; which formula does each convention, including DEFAULT_COMPOUNDING, use?
