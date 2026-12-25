import numpy as np
import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries
from src.quantlib.fundmath import npv


def _flow(day, amount):
    kind = "capital_call" if amount < 0 else "distribution"
    return CashFlow(date=day, amount=amount, kind=kind, currency="USD")


def _series(*pairs):
    return CashFlowSeries(flows=tuple(_flow(d, a) for d, a in pairs))


def test_zero_rate_is_sum_of_amounts():
    s = _series(("2021-01-01", -100.0), ("2021-07-01", 30.0), ("2023-03-15", 90.0))
    # -100 + 30 + 90 = 20
    assert npv(s, 0.0) == pytest.approx(20.0)


def test_one_year_discounting():
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    # 365 days / 365 = 1 year; -100 + 110 / 1.08 = 1.8518518...
    assert npv(s, 0.08, days_per_year=365.0) == pytest.approx(-100.0 + 110.0 / 1.08)


def test_two_year_compounding():
    s = _series(("2021-01-01", -100.0), ("2023-01-01", 121.0))
    # 730 days / 365 = 2 years; -100 + 121 / 1.1**2 = 0
    assert npv(s, 0.10, days_per_year=365.0) == pytest.approx(0.0, abs=1e-9)


def test_fractional_year_uses_actual_days():
    s = _series(("2021-01-01", -100.0), ("2021-04-11", 105.0))
    # 30 (rest of Jan) + 28 + 31 + 11 = 100 days; -100 + 105 / 1.2**(100/365)
    expected = -100.0 + 105.0 / np.power(1.2, 100.0 / 365.0)
    assert npv(s, 0.2, days_per_year=365.0) == pytest.approx(expected)


def test_days_per_year_changes_year_fraction():
    s = _series(("2021-01-01", -100.0), ("2021-12-27", 110.0))
    # 360 days / 360 = 1 year; -100 + 110 / 1.1 = 0
    assert npv(s, 0.10, days_per_year=360.0) == pytest.approx(0.0, abs=1e-9)


def test_leap_year_counts_366_days():
    s = _series(("2024-01-01", -100.0), ("2025-01-01", 110.0))
    # 366 days / 365; -100 + 110 / 1.1**(366/365)
    expected = -100.0 + 110.0 / 1.1 ** (366.0 / 365.0)
    assert npv(s, 0.10, days_per_year=365.0) == pytest.approx(expected)


def test_discounts_to_earliest_date_regardless_of_input_order():
    s = _series(("2022-01-01", 110.0), ("2021-01-01", -100.0))
    # earliest is 2021-01-01; -100 + 110 / 1.25 = -12
    assert npv(s, 0.25, days_per_year=365.0) == pytest.approx(-12.0)


def test_first_flow_positive():
    s = _series(("2021-01-01", 100.0), ("2022-01-01", -110.0))
    # 100 - 110 / 1.25 = 12
    assert npv(s, 0.25, days_per_year=365.0) == pytest.approx(12.0)


def test_multiple_flows_including_same_date():
    s = _series(
        ("2021-01-01", -100.0),
        ("2022-01-01", -50.0),
        ("2022-01-01", 80.0),
        ("2023-01-01", 144.0),
    )
    # -100 + (-50 + 80) / 1.2 + 144 / 1.44 = -100 + 25 + 100 = 25
    assert npv(s, 0.2, days_per_year=365.0) == pytest.approx(25.0)


def test_negative_rate_above_minus_one():
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 60.0))
    # -100 + 60 / (1 - 0.5) = 20
    assert npv(s, -0.5, days_per_year=365.0) == pytest.approx(20.0)


def test_returns_float():
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    assert isinstance(npv(s, 0.05), float)


@pytest.mark.parametrize("rate", [-1.0, -1.5])
def test_rate_at_or_below_minus_one_raises(rate):
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    with pytest.raises(ValueError):
        npv(s, rate)


def test_unknown_policy_raises():
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    with pytest.raises(ValueError):
        npv(s, 0.1, valuations="not_a_real_policy")


def test_single_flow_raises():
    with pytest.raises(ValueError):
        npv(_series(("2021-01-01", -100.0)), 0.1)


def test_empty_series_raises():
    with pytest.raises(ValueError):
        npv(CashFlowSeries(), 0.1)


def test_all_flows_on_one_date_raises():
    s = _series(("2021-01-01", -100.0), ("2021-01-01", 110.0))
    with pytest.raises(ValueError):
        npv(s, 0.1)


@pytest.mark.parametrize("bad", [None, [-100.0, 110.0], (-100.0, 110.0)])
def test_non_series_raises_type_error(bad):
    with pytest.raises(TypeError):
        npv(bad, 0.1)


# NOT SETTLED: VALUATION_POLICIES, the default policy, how NAV marks are labelled and the default days_per_year are not given; what are they, and what does each policy do with NAV marks?
# NOT SETTLED: if a policy drops the earliest flow, is discounting from the original series' first date or from the first surviving flow's date?
