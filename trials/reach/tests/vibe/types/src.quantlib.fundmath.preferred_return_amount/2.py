import datetime as dt

import numpy as np
import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries
from src.quantlib.fundmath import preferred_return_amount


def _call(date, amount=100.0):
    # Positive is into the holder, so capital paid in by the LP is negative.
    return CashFlow(date=date, amount=-amount, kind="capital_call", currency="USD")


def _series(*flows):
    return CashFlowSeries(flows=tuple(flows))


def _pref(series, **kwargs):
    params = {"rate": 0.08, "compounding": "compound", "days_per_year": 365.0}
    params.update(kwargs)
    return preferred_return_amount(series, **params)


def test_compound_two_years():
    # 730 days / 365 = 2 years; 100 * (1.08**2 - 1) = 16.64
    result = _pref(_series(_call("2021-01-01")), as_of="2023-01-01")
    assert result == pytest.approx(16.64)


def test_simple_two_years():
    # 100 * 0.08 * 2 = 16.0
    result = _pref(_series(_call("2021-01-01")), as_of="2023-01-01", compounding="simple")
    assert result == pytest.approx(16.0)


def test_compound_fractional_year():
    # 73 days / 365 = 0.2 years; 100 * (1.08**0.2 - 1)
    result = _pref(_series(_call("2021-01-01")), as_of="2021-03-15")
    assert result == pytest.approx(100.0 * (np.power(1.08, 0.2) - 1.0))


def test_simple_fractional_year():
    # 73 days / 365 = 0.2 years; 100 * 0.08 * 0.2 = 1.6
    result = _pref(_series(_call("2021-01-01")), as_of="2021-03-15", compounding="simple")
    assert result == pytest.approx(1.6)


def test_days_per_year_sets_year_fraction():
    # 2021-01-01 to 2021-12-27 is 360 days; 360 / 360 = 1; 100 * 0.08 * 1 = 8.0
    result = _pref(
        _series(_call("2021-01-01")),
        as_of="2021-12-27",
        compounding="simple",
        days_per_year=360.0,
    )
    assert result == pytest.approx(8.0)


@pytest.mark.parametrize(
    "compounding, expected",
    [
        # 100 * (1.08**2 - 1) + 50 * (1.08**1 - 1) = 16.64 + 4.0 = 20.64
        ("compound", 20.64),
        # 100 * 0.08 * 2 + 50 * 0.08 * 1 = 16.0 + 4.0 = 20.0
        ("simple", 20.0),
    ],
)
def test_each_contribution_accrues_from_its_own_date(compounding, expected):
    series = _series(_call("2021-01-01", 100.0), _call("2022-01-01", 50.0))
    result = _pref(series, as_of="2023-01-01", compounding=compounding)
    assert result == pytest.approx(expected)


def test_as_of_omitted_uses_latest_flow_date():
    # Latest date 2022-01-01: 100 * 0.08 * 1 + 50 * 0.08 * 0 = 8.0
    series = _series(_call("2021-01-01", 100.0), _call("2022-01-01", 50.0))
    assert _pref(series) == pytest.approx(8.0)


@pytest.mark.parametrize("as_of", [dt.date(2022, 1, 1), dt.datetime(2022, 1, 1), "2022-01-01"])
def test_as_of_accepted_types(as_of):
    # 1 year; 100 * 0.08 = 8.0
    assert _pref(_series(_call("2021-01-01")), as_of=as_of) == pytest.approx(8.0)


def test_as_of_on_contribution_date_accrues_nothing():
    # 0 years; 100 * (1.08**0 - 1) = 0
    result = _pref(_series(_call("2021-01-01")), as_of="2021-01-01")
    assert result == pytest.approx(0.0)


def test_zero_rate_owes_nothing():
    # 100 * ((1 + 0)**1 - 1) = 0
    result = _pref(_series(_call("2021-01-01")), rate=0.0, as_of="2022-01-01")
    assert result == pytest.approx(0.0)


def test_kind_outside_contribution_kinds_is_not_capital_in():
    # Nothing has been drawn under these labels, so 0.0
    result = _pref(
        _series(_call("2021-01-01")),
        as_of="2022-01-01",
        contribution_kinds=("coupon",),
    )
    assert result == 0.0


def test_explicit_contribution_kinds_counts_named_kind():
    # 100 * 0.08 * 1 = 8.0
    result = _pref(
        _series(_call("2021-01-01")),
        as_of="2022-01-01",
        contribution_kinds=("capital_call",),
    )
    assert result == pytest.approx(8.0)


def test_series_without_contributions_returns_zero():
    coupon = CashFlow(date="2021-01-01", amount=10.0, kind="coupon", currency="USD")
    assert _pref(_series(coupon), as_of="2022-01-01") == 0.0


def test_empty_series_with_as_of_returns_zero():
    assert _pref(CashFlowSeries(), as_of="2022-01-01") == 0.0


def test_empty_series_without_as_of_raises():
    with pytest.raises(ValueError):
        _pref(CashFlowSeries())


def test_as_of_before_a_contribution_raises():
    series = _series(_call("2021-01-01"), _call("2022-01-01"))
    with pytest.raises(ValueError):
        _pref(series, as_of="2021-06-01")


@pytest.mark.parametrize("rate", [-0.01, float("nan"), float("inf")])
def test_invalid_rate_raises(rate):
    with pytest.raises(ValueError):
        _pref(_series(_call("2021-01-01")), rate=rate, as_of="2022-01-01")


def test_unknown_compounding_raises():
    with pytest.raises(ValueError):
        _pref(_series(_call("2021-01-01")), as_of="2022-01-01", compounding="not_a_convention")


def test_non_series_raises_type_error():
    with pytest.raises(TypeError):
        _pref([_call("2021-01-01")], as_of="2022-01-01")


# NOT SETTLED: whether distributions reduce the capital that accrues or the preferred return still owed, so should "owed" be net of earlier distributions, and if so in what order are they applied?
