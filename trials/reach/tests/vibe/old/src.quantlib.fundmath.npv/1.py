# The documentation does not say how to build a CashFlowSeries. This file ASSUMES
# CashFlowSeries([CashFlow(date, amount), ...]), with both names exposed by fundmath.
# A failure inside make_series is a problem with that assumption, not with npv.
from datetime import date, timedelta

import numpy as np
import pytest

from src.quantlib import fundmath
from src.quantlib.fundmath import npv

START = date(2021, 1, 1)


def make_series(pairs):
    return fundmath.CashFlowSeries([fundmath.CashFlow(d, a) for d, a in pairs])


def after(days):
    return START + timedelta(days=days)


def test_zero_rate_is_sum_of_amounts():
    series = make_series([(START, -100.0), (after(100), 30.0), (after(500), 90.0)])
    # -100 + 30 + 90 = 20
    assert npv(series, 0.0) == pytest.approx(20.0)


def test_one_year_at_break_even_rate():
    series = make_series([(START, -100.0), (after(365), 110.0)])
    # -100 + 110 / 1.1**(365/365) = 0
    assert npv(series, 0.10, days_per_year=365.0) == pytest.approx(0.0, abs=1e-9)


def test_two_years_compounds_annually():
    series = make_series([(START, -100.0), (after(730), 121.0)])
    # -100 + 121 / 1.1**2 = -100 + 100 = 0
    assert npv(series, 0.10, days_per_year=365.0) == pytest.approx(0.0, abs=1e-9)


def test_multiple_flows():
    series = make_series([(START, -1000.0), (after(365), 540.0), (after(730), 583.2)])
    # -1000 + 540/1.08 + 583.2/1.08**2 = -1000 + 500 + 500 = 0
    assert npv(series, 0.08, days_per_year=365.0) == pytest.approx(0.0, abs=1e-9)


def test_fractional_year():
    series = make_series([(START, -100.0), (after(73), 150.0)])
    # year fraction = 73/365 = 0.2; -100 + 150 / 1.25**0.2
    expected = -100.0 + 150.0 / np.power(1.25, 0.2)
    assert npv(series, 0.25, days_per_year=365.0) == pytest.approx(expected)


@pytest.mark.parametrize("basis", [360.0, 365.0, 365.25])
def test_days_per_year_sets_year_fraction(basis):
    series = make_series([(START, -100.0), (after(360), 200.0)])
    # -100 + 200 / 1.2**(360/basis)
    expected = -100.0 + 200.0 / 1.2 ** (360.0 / basis)
    assert npv(series, 0.20, days_per_year=basis) == pytest.approx(expected)


def test_negative_rate_above_minus_one():
    series = make_series([(START, -100.0), (after(365), 60.0)])
    # -100 + 60 / (1 - 0.5) = -100 + 120 = 20
    assert npv(series, -0.5, days_per_year=365.0) == pytest.approx(20.0)


def test_discounts_from_earliest_date_regardless_of_input_order():
    series = make_series([(after(365), 220.0), (START, -100.0)])
    # -100 + 220 / 1.1 = 100
    assert npv(series, 0.10, days_per_year=365.0) == pytest.approx(100.0)


def test_same_date_flows_both_count():
    series = make_series([(START, -60.0), (START, -40.0), (after(365), 132.0)])
    # -60 - 40 + 132 / 1.1 = 20
    assert npv(series, 0.10, days_per_year=365.0) == pytest.approx(20.0)


def test_every_policy_agrees_without_nav_marks():
    series = make_series([(START, -100.0), (after(365), 132.0)])
    for policy in fundmath.VALUATION_POLICIES:
        # no NAV marks: -100 + 132 / 1.1 = 20
        result = npv(series, 0.10, valuations=policy, days_per_year=365.0)
        assert result == pytest.approx(20.0)


@pytest.mark.parametrize("bad", [None, [(START, -100.0), (after(365), 110.0)], 5.0])
def test_non_series_raises_type_error(bad):
    with pytest.raises(TypeError):
        npv(bad, 0.1)


@pytest.mark.parametrize("rate", [-1.0, -1.5])
def test_rate_at_or_below_minus_one_raises(rate):
    series = make_series([(START, -100.0), (after(365), 110.0)])
    with pytest.raises(ValueError):
        npv(series, rate)


def test_unknown_policy_raises():
    series = make_series([(START, -100.0), (after(365), 110.0)])
    with pytest.raises(ValueError):
        npv(series, 0.1, valuations="not-a-real-policy")


def test_single_flow_raises():
    with pytest.raises(ValueError):
        npv(make_series([(START, -100.0)]), 0.1)


def test_all_flows_on_one_date_raises():
    with pytest.raises(ValueError):
        npv(make_series([(START, -100.0), (START, 110.0)]), 0.1)


# NOT SETTLED: VALUATION_POLICIES and its NAV rules were not given; which NAV marks does each policy, including the default, count in the present value?
# NOT SETTLED: DEFAULT_DAYS_PER_YEAR has no stated value; is the default day basis 365, 365.25 or something else?
