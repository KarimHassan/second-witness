import datetime as dt
import sys

import numpy as np
import pytest

from src.quantlib.fundmath import (
    DEFAULT_DAYS_PER_YEAR,
    DEFAULT_VALUATION_POLICY,
    CashFlowSeries,
    npv,
)

D0 = dt.date(2021, 1, 1)
D1 = dt.date(2022, 1, 1)  # D0 + 365 days
D2 = dt.date(2023, 1, 1)  # D0 + 730 days


def _builders():
    # The CashFlowSeries constructor is not documented, so try common forms.
    for name in ("from_pairs", "from_tuples"):
        if hasattr(CashFlowSeries, name):
            yield getattr(CashFlowSeries, name)
    cash_flow = getattr(sys.modules[CashFlowSeries.__module__], "CashFlow", None)
    if cash_flow is not None:
        yield lambda pairs: CashFlowSeries([cash_flow(d, a) for d, a in pairs])
    yield lambda pairs: CashFlowSeries(list(pairs))
    yield lambda pairs: CashFlowSeries([d for d, _ in pairs], [a for _, a in pairs])


def make_series(*pairs):
    probe = [(D0, -1.0), (D1, 1.0)]
    for build in _builders():
        try:
            usable = isinstance(build(probe), CashFlowSeries)
        except Exception:
            continue
        if usable:
            return build(list(pairs))
    raise RuntimeError("test setup: could not construct a CashFlowSeries")


def value(series, rate, days=365.0):
    return npv(series, rate, days_per_year=days)


def test_zero_rate_is_sum_of_amounts():
    s = make_series((D0, -1000.0), (D1, 250.0), (D2, 900.0))
    # -1000 + 250 + 900 = 150
    assert value(s, 0.0) == pytest.approx(150.0)


def test_one_year_break_even():
    s = make_series((D0, -100.0), (D1, 110.0))
    # -100 + 110 / 1.10^(365/365) = 0
    assert value(s, 0.10) == pytest.approx(0.0, abs=1e-9)


def test_multiple_periods():
    s = make_series((D0, -1000.0), (D1, 500.0), (D2, 700.0))
    # -1000 + 500/1.08 + 700/1.08^2
    # = -1000 + 462.962962963 + 600.137174211 = 63.100137174
    assert value(s, 0.08) == pytest.approx(63.100137174, abs=1e-8)


def test_fractional_year():
    s = make_series((D0, -100.0), (D0 + dt.timedelta(days=73), 120.0))
    # t = 73/365 = 0.2; -100 + 120 / 1.5^0.2
    expected = -100.0 + 120.0 / np.power(1.5, 0.2)
    assert value(s, 0.5) == pytest.approx(expected)


def test_negative_rate_above_minus_one():
    s = make_series((D0, -100.0), (D1, 60.0))
    # -100 + 60 / (1 - 0.5)^1 = 20
    assert value(s, -0.5) == pytest.approx(20.0)


def test_days_per_year_changes_year_fraction():
    s = make_series((D0, -100.0), (D1, 110.0))
    # t = 365/730 = 0.5; -100 + 110 / 1.21^0.5 = -100 + 110/1.1 = 0
    assert value(s, 0.21, days=730.0) == pytest.approx(0.0, abs=1e-9)


def test_present_value_is_at_earliest_date_regardless_of_input_order():
    s = make_series((D2, 121.0), (D0, -50.0))
    # -50 + 121 / 1.1^2 = -50 + 100 = 50
    assert value(s, 0.10) == pytest.approx(50.0)


def test_flows_sharing_a_later_date_are_both_counted():
    s = make_series((D0, -100.0), (D1, 44.0), (D1, 66.0))
    # -100 + (44 + 66) / 1.1 = 0
    assert value(s, 0.10) == pytest.approx(0.0, abs=1e-9)


def test_omitted_keywords_match_documented_defaults():
    s = make_series((D0, -100.0), (D2, 130.0))
    explicit = npv(
        s,
        0.07,
        valuations=DEFAULT_VALUATION_POLICY,
        days_per_year=DEFAULT_DAYS_PER_YEAR,
    )
    # same arguments, so the same value
    assert npv(s, 0.07) == pytest.approx(explicit)


@pytest.mark.parametrize("bad", [None, [(D0, -100.0), (D1, 110.0)]])
def test_non_series_raises_type_error(bad):
    with pytest.raises(TypeError):
        npv(bad, 0.1)


@pytest.mark.parametrize("rate", [-1.0, -1.5])
def test_rate_at_or_below_minus_one_raises(rate):
    s = make_series((D0, -100.0), (D1, 110.0))
    with pytest.raises(ValueError):
        npv(s, rate)


def test_unknown_policy_raises():
    s = make_series((D0, -100.0), (D1, 110.0))
    with pytest.raises(ValueError):
        npv(s, 0.1, valuations="not-a-real-policy")


def test_fewer_than_two_flows_raises():
    with pytest.raises(ValueError):
        npv(make_series((D0, -100.0)), 0.1)


def test_all_flows_on_one_date_raises():
    with pytest.raises(ValueError):
        npv(make_series((D0, -100.0), (D0, 110.0)), 0.1)


# NOT SETTLED: VALUATION_POLICIES is referred to but not shown, so NAV handling is untested; which policies exist, and which NAV marks does each one include?
