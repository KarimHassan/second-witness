import numpy as np
import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries
from src.quantlib.fundmath import npv


def _flow(day, amount, kind=None):
    if kind is None:
        kind = "capital_call" if amount < 0 else "distribution"
    return CashFlow(date=day, amount=amount, kind=kind, currency="USD")


def _series(*pairs):
    return CashFlowSeries(flows=tuple(_flow(d, a) for d, a in pairs))


def test_zero_rate_is_sum_of_amounts():
    s = _series(("2020-01-01", -1000.0), ("2020-07-15", 250.0), ("2023-03-31", 900.0))
    # -1000 + 250 + 900 = 150
    assert npv(s, 0.0) == pytest.approx(150.0)


def test_one_year_break_even():
    # 2021-01-01 to 2022-01-01 is 365 days, so t = 365/365 = 1
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    # -100 + 110 / 1.1 = 0
    assert npv(s, 0.10, days_per_year=365.0) == pytest.approx(0.0, abs=1e-9)


def test_two_year_compounding():
    # 730 days / 365 = 2 years
    s = _series(("2021-01-01", -50.0), ("2023-01-01", 121.0))
    # -50 + 121 / 1.1**2 = -50 + 100 = 50
    assert npv(s, 0.10, days_per_year=365.0) == pytest.approx(50.0)


def test_fractional_year_uses_day_basis():
    # 2021-01-01 to 2021-06-30 is 180 days, so t = 180/360 = 0.5
    s = _series(("2021-01-01", -100.0), ("2021-06-30", 220.0))
    # -100 + 220 / 1.21**0.5 = -100 + 220 / 1.1 = 100
    assert npv(s, 0.21, days_per_year=360.0) == pytest.approx(100.0)


def test_days_per_year_changes_year_fraction():
    # 360 days after 2021-01-01 is 2021-12-27
    s = _series(("2021-01-01", -100.0), ("2021-12-27", 110.0))
    # t = 360/360 = 1: -100 + 110 / 1.1 = 0
    assert npv(s, 0.10, days_per_year=360.0) == pytest.approx(0.0, abs=1e-9)
    # t = 360/180 = 2: -100 + 110 / 1.1**2 = -100 + 90.90909090909091
    assert npv(s, 0.10, days_per_year=180.0) == pytest.approx(-9.090909090909092)


def test_multiple_flows_discounted_from_earliest_date():
    # supplied out of order; t = 0, 1 (365 days), 2 (730 days)
    s = _series(("2023-01-01", 144.0), ("2021-01-01", -100.0), ("2022-01-01", 60.0))
    # -100 + 60/1.2 + 144/1.44 = -100 + 50 + 100 = 50
    assert npv(s, 0.20, days_per_year=365.0) == pytest.approx(50.0)


def test_same_day_flows_alongside_later_flow():
    s = _series(("2021-01-01", -100.0), ("2021-01-01", 20.0), ("2022-01-01", 108.0))
    # -100 + 20 + 108/1.08 = -100 + 20 + 100 = 20
    assert npv(s, 0.08, days_per_year=365.0) == pytest.approx(20.0)


def test_negative_rate_above_minus_one():
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 50.0))
    # -100 + 50 / (1 - 0.5) = -100 + 100 = 0
    assert npv(s, -0.5, days_per_year=365.0) == pytest.approx(0.0, abs=1e-9)


def test_matches_vectorised_discounting():
    s = _series(("2021-01-01", -500.0), ("2021-04-11", 40.0), ("2022-08-24", 610.0))
    amounts = np.array([-500.0, 40.0, 610.0])
    # day offsets: 0, 31+28+31+10 = 100, 365+31+28+31+30+31+30+31+23 = 600
    years = np.array([0.0, 100.0, 600.0]) / 365.0
    # sum(amount / 1.07**t)
    expected = float(np.sum(amounts / np.power(1.07, years)))
    assert npv(s, 0.07, days_per_year=365.0) == pytest.approx(expected)


@pytest.mark.parametrize("rate", [-1.0, -1.5])
def test_rate_at_or_below_minus_one_raises(rate):
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    with pytest.raises(ValueError):
        npv(s, rate)


def test_non_series_raises_type_error():
    flows = [_flow("2021-01-01", -100.0), _flow("2022-01-01", 110.0)]
    with pytest.raises(TypeError):
        npv(flows, 0.1)


def test_unknown_policy_raises():
    s = _series(("2021-01-01", -100.0), ("2022-01-01", 110.0))
    with pytest.raises(ValueError):
        npv(s, 0.1, valuations="not_a_real_policy")


def test_single_flow_raises():
    s = _series(("2021-01-01", -100.0))
    with pytest.raises(ValueError):
        npv(s, 0.1)


def test_all_flows_on_one_date_raises():
    s = _series(("2021-01-01", -100.0), ("2021-01-01", 110.0))
    with pytest.raises(ValueError):
        npv(s, 0.1)


# NOT SETTLED: the value of DEFAULT_DAYS_PER_YEAR is not given, so what day basis should apply when days_per_year is omitted (365, 365.25 or another)?
# NOT SETTLED: the VALUATION_POLICIES names and their treatment of NAV marks are not given, so which NAV marks should each policy, including the default, count in the present value?
