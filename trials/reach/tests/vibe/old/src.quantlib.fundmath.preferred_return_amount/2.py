import datetime as dt

import numpy as np
import pytest

from src.quantlib.fundmath import (
    CONTRIBUTION_KINDS,
    CashFlow,
    CashFlowSeries,
    preferred_return_amount,
)

# The constructor is not part of the supplied documentation. These helpers assume
# CashFlowSeries([CashFlow(date=..., amount=..., kind=...)]), with contributions
# negative (LP sign convention).
KIND = sorted(CONTRIBUTION_KINDS)[0]


def _flow(date, amount, kind=KIND):
    return CashFlow(date=date, amount=amount, kind=kind)


def _draw(date, size):
    return _flow(date, -size)


def _series(*flows):
    return CashFlowSeries(list(flows))


D2021 = dt.date(2021, 1, 1)
D2022 = dt.date(2022, 1, 1)  # 365 days after D2021
D2023 = dt.date(2023, 1, 1)  # 730 days after D2021, 365 after D2022


def _pref(series, **kwargs):
    params = {"rate": 0.08, "compounding": "compound", "days_per_year": 365.0}
    params.update(kwargs)
    return preferred_return_amount(series, **params)


def test_compound_single_draw_two_years():
    # 1000 * ((1.08 ** 2) - 1) = 1000 * 0.1664 = 166.4
    result = _pref(_series(_draw(D2021, 1000.0)), as_of=D2023)
    assert result == pytest.approx(166.4)


def test_simple_single_draw_two_years():
    # 1000 * 0.08 * 2 = 160
    result = _pref(_series(_draw(D2021, 1000.0)), as_of=D2023, compounding="simple")
    assert result == pytest.approx(160.0)


def test_compound_each_draw_accrues_from_own_date():
    series = _series(_draw(D2021, 1000.0), _draw(D2022, 500.0))
    # 1000 * (1.08**2 - 1) + 500 * (1.08 - 1) = 166.4 + 40 = 206.4
    assert _pref(series, as_of=D2023) == pytest.approx(206.4)


def test_simple_each_draw_accrues_from_own_date():
    series = _series(_draw(D2021, 1000.0), _draw(D2022, 500.0))
    # 1000 * 0.08 * 2 + 500 * 0.08 * 1 = 160 + 40 = 200
    assert _pref(series, as_of=D2023, compounding="simple") == pytest.approx(200.0)


def test_compound_fractional_year():
    # 73 days / 365 = 0.2 years; 1000 * (1.08**0.2 - 1)
    expected = 1000.0 * (np.power(1.08, 0.2) - 1.0)
    result = _pref(_series(_draw(D2021, 1000.0)), as_of=D2021 + dt.timedelta(days=73))
    assert result == pytest.approx(expected)


def test_days_per_year_sets_year_fraction():
    # 365 days / 360 = 73/72 years; 1000 * 0.08 * 365/360 = 81.111...
    result = _pref(
        _series(_draw(D2021, 1000.0)),
        as_of=D2022,
        compounding="simple",
        days_per_year=360.0,
    )
    assert result == pytest.approx(1000.0 * 0.08 * 365.0 / 360.0)


def test_omitted_as_of_uses_latest_contribution_date():
    series = _series(_draw(D2021, 1000.0), _draw(D2022, 500.0))
    # as_of = D2022: 1000 * 0.08 * 1 + 500 * 0.08 * 0 = 80
    assert _pref(series, compounding="simple") == pytest.approx(80.0)


def test_omitted_as_of_uses_latest_flow_even_if_not_a_contribution():
    series = _series(_draw(D2021, 1000.0), _flow(D2023, 0.0, "distribution"))
    # as_of = D2023: 1000 * 0.08 * 2 = 160
    assert _pref(series, compounding="simple") == pytest.approx(160.0)


@pytest.mark.parametrize("as_of", [D2022, dt.datetime(2022, 1, 1), "2022-01-01"])
def test_as_of_accepts_date_datetime_and_string(as_of):
    # 1000 * (1.08**1 - 1) = 80
    assert _pref(_series(_draw(D2021, 1000.0)), as_of=as_of) == pytest.approx(80.0)


@pytest.mark.parametrize("compounding", ["compound", "simple"])
def test_zero_rate_owes_nothing(compounding):
    # (1 + 0)**2 - 1 = 0 and 0 * 2 = 0
    result = _pref(
        _series(_draw(D2021, 1000.0)), rate=0.0, as_of=D2023, compounding=compounding
    )
    assert result == pytest.approx(0.0)


def test_as_of_on_draw_date_owes_nothing():
    # years = 0, so 1.08**0 - 1 = 0
    assert _pref(_series(_draw(D2021, 1000.0)), as_of=D2021) == pytest.approx(0.0)


def test_empty_series_with_as_of_returns_zero():
    # nothing drawn
    assert _pref(_series(), as_of=D2022) == 0.0


def test_no_counted_contributions_returns_zero():
    series = _series(_draw(D2021, 1000.0))
    # the only flow's kind is not counted as capital in
    assert _pref(series, as_of=D2023, contribution_kinds=()) == 0.0


def test_non_series_raises_type_error():
    with pytest.raises(TypeError):
        preferred_return_amount([1.0, 2.0], rate=0.08, as_of=D2022)


@pytest.mark.parametrize("rate", [-0.01, float("nan"), float("inf")])
def test_invalid_rate_raises(rate):
    with pytest.raises(ValueError):
        _pref(_series(_draw(D2021, 1000.0)), rate=rate, as_of=D2022)


def test_unknown_compounding_raises():
    with pytest.raises(ValueError):
        _pref(_series(_draw(D2021, 1000.0)), as_of=D2022, compounding="not-a-convention")


def test_as_of_before_a_contribution_raises():
    series = _series(_draw(D2021, 1000.0), _draw(D2023, 500.0))
    with pytest.raises(ValueError):
        _pref(series, as_of=D2022)


def test_empty_series_without_as_of_raises():
    with pytest.raises(ValueError):
        _pref(_series())


# NOT SETTLED: the effect of earlier distributions is not stated; should distributions reduce the capital accruing or the preferred return still owed, or is the result gross of them?
