import datetime as dt

import numpy as np
import pytest

from src.quantlib.fundmath import (
    CONTRIBUTION_KINDS,
    DEFAULT_DAYS_PER_YEAR,
    DEFAULT_PREFERRED_COMPOUNDING,
    CashFlow,
    CashFlowSeries,
    preferred_return_amount,
)

# The constructors of CashFlow and CashFlowSeries are not in the documentation
# supplied. These helpers assume CashFlow(date=, amount=, kind=), with
# contributions entered as negative amounts (investor sign convention).

KIND = "contribution" if "contribution" in CONTRIBUTION_KINDS else sorted(CONTRIBUTION_KINDS)[0]


def draw(date, amount=1000.0, kind=KIND):
    return CashFlow(date=date, amount=-amount, kind=kind)


def make(*flows):
    return CashFlowSeries(list(flows))


D0 = dt.date(2021, 1, 1)
D1 = dt.date(2022, 1, 1)  # D0 + 365 days
D2 = dt.date(2023, 1, 1)  # D0 + 730 days


def pref(series, **kwargs):
    params = dict(rate=0.08, as_of=D2, compounding="compound", days_per_year=365.0)
    params.update(kwargs)
    return preferred_return_amount(series, **params)


def test_compound_single_contribution():
    # 1000 * (1.08**(730/365) - 1) = 1000 * (1.1664 - 1) = 166.4
    assert pref(make(draw(D0))) == pytest.approx(166.4)


def test_simple_single_contribution():
    # 1000 * 0.08 * (730/365) = 160
    assert pref(make(draw(D0)), compounding="simple") == pytest.approx(160.0)


def test_compound_each_draw_accrues_from_own_date():
    # 1000*(1.08**2 - 1) + 1000*(1.08**1 - 1) = 166.4 + 80 = 246.4
    assert pref(make(draw(D0), draw(D1))) == pytest.approx(246.4)


def test_simple_each_draw_accrues_from_own_date():
    # 1000*0.08*2 + 500*0.08*1 = 160 + 40 = 200
    series = make(draw(D0), draw(D1, 500.0))
    assert pref(series, compounding="simple") == pytest.approx(200.0)


def test_later_call_owes_less_than_all_on_day_one():
    # day one: 2000*0.1664 = 332.8; split: 166.4 + 80 = 246.4
    early = pref(make(draw(D0, 2000.0)))
    split = pref(make(draw(D0), draw(D1)))
    assert early == pytest.approx(332.8)
    assert split == pytest.approx(246.4)
    assert split < early


@pytest.mark.parametrize(
    "compounding, expected",
    [
        # 73/365 = 0.2 years; 1000*(1.08**0.2 - 1)
        ("compound", 1000.0 * (1.08 ** 0.2 - 1.0)),
        # 1000*0.08*0.2 = 16
        ("simple", 16.0),
    ],
)
def test_fractional_year(compounding, expected):
    result = pref(make(draw(D0)), as_of=D0 + dt.timedelta(days=73), compounding=compounding)
    assert result == pytest.approx(expected)


def test_days_per_year_sets_year_fraction():
    # 360 days / 360 = 1 year; 1000*0.08*1 = 80
    result = pref(
        make(draw(D0)),
        as_of=D0 + dt.timedelta(days=360),
        days_per_year=360.0,
        compounding="simple",
    )
    assert result == pytest.approx(80.0)


def test_leap_year_counts_actual_days():
    # 2020-01-01 to 2021-01-01 = 366 days; 1000*0.08*366/365
    result = pref(make(draw(dt.date(2020, 1, 1))), as_of=D0, compounding="simple")
    assert result == pytest.approx(1000.0 * 0.08 * 366 / 365)


def test_contribution_on_as_of_date_accrues_nothing():
    # 166.4 from D0 + 1000*(1.08**0 - 1) = 0 from D2
    assert pref(make(draw(D0), draw(D2))) == pytest.approx(166.4)


def test_zero_rate():
    # 1000*((1+0)**2 - 1) = 0
    assert pref(make(draw(D0)), rate=0.0) == pytest.approx(0.0)


def test_result_is_positive_float():
    result = pref(make(draw(D0)))
    assert isinstance(result, float)
    assert result > 0


def test_flow_order_does_not_matter():
    # 166.4 + 80 = 246.4
    assert pref(make(draw(D1), draw(D0))) == pytest.approx(246.4)


def test_many_draws_match_sum_of_each():
    offsets = np.arange(0, 700, 70)
    series = make(*[draw(D0 + dt.timedelta(days=int(n)), 100.0) for n in offsets])
    # sum of 100 * (1.08**((730 - offset)/365) - 1)
    expected = float(np.sum(100.0 * (1.08 ** ((730 - offsets) / 365.0) - 1.0)))
    assert pref(series) == pytest.approx(expected)


def test_as_of_none_uses_latest_flow_date():
    # latest flow is D2 (zero distribution); 1000*(1.08**2 - 1) = 166.4
    series = make(draw(D0), CashFlow(date=D2, amount=0.0, kind="distribution"))
    assert pref(series, as_of=None) == pytest.approx(166.4)


@pytest.mark.parametrize("as_of", [D2, dt.datetime(2023, 1, 1), "2023-01-01"])
def test_as_of_accepted_types(as_of):
    # 1000*(1.08**2 - 1) = 166.4
    assert pref(make(draw(D0)), as_of=as_of) == pytest.approx(166.4)


def test_nothing_drawn_empty_series():
    # no capital drawn, so 0
    assert pref(make()) == 0.0


def test_kinds_not_listed_are_not_capital():
    # no flow has a counted kind, so 0
    assert pref(make(draw(D0)), contribution_kinds=("unused_kind",)) == 0.0


def test_contribution_kinds_accepts_one_shot_iterable():
    # both draws counted: 166.4 + 80 = 246.4
    result = pref(make(draw(D0), draw(D1)), contribution_kinds=iter([KIND]))
    assert result == pytest.approx(246.4)


def test_defaults_match_documented_constants():
    series = make(draw(D0))
    explicit = preferred_return_amount(
        series,
        rate=0.08,
        as_of=D2,
        compounding=DEFAULT_PREFERRED_COMPOUNDING,
        days_per_year=DEFAULT_DAYS_PER_YEAR,
        contribution_kinds=CONTRIBUTION_KINDS,
    )
    assert preferred_return_amount(series, rate=0.08, as_of=D2) == pytest.approx(explicit)


def test_non_series_raises_type_error():
    with pytest.raises(TypeError):
        pref([draw(D0)])


@pytest.mark.parametrize("rate", [-0.01, np.nan, np.inf, -np.inf])
def test_bad_rate_raises(rate):
    with pytest.raises(ValueError):
        pref(make(draw(D0)), rate=rate)


def test_unknown_compounding_raises():
    with pytest.raises(ValueError):
        pref(make(draw(D0)), compounding="not_a_convention")


def test_as_of_before_a_contribution_raises():
    with pytest.raises(ValueError):
        pref(make(draw(D0), draw(D2)), as_of=D1)


def test_as_of_omitted_for_empty_series_raises():
    with pytest.raises(ValueError):
        pref(make(), as_of=None)


# NOT SETTLED: distributions are not mentioned in the accrual rule; should a return of capital or a pref payment before as_of reduce the accruing balance or the amount owed?
# NOT SETTLED: the sign of contribution amounts in the series is not stated; are capital calls negative (as these tests assume), positive, or counted by absolute value?
