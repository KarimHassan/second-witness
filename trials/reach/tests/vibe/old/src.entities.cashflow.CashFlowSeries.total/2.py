from datetime import date

import numpy as np
import pytest

from src.entities.cashflow import VALUATION_KINDS, CashFlow, CashFlowSeries

# The outline does not show the CashFlow constructor. These tests assume the
# keywords date, amount, kind and currency, and the kinds "call" and "distribution".


def _flow(day, amount, kind, currency="USD"):
    return CashFlow(date=day, amount=amount, kind=kind, currency=currency)


def _nav_kind():
    matches = [k for k in VALUATION_KINDS if str(k).lower() == "nav"]
    assert matches, "documentation names NAV as a valuation mark"
    return matches[0]


def _settled():
    return [
        _flow(date(2020, 1, 1), -100.0, "call"),
        _flow(date(2021, 1, 1), 30.0, "distribution"),
        _flow(date(2022, 1, 1), 45.5, "distribution"),
    ]


def test_total_sums_signed_amounts():
    series = CashFlowSeries(tuple(_settled()))
    # -100 + 30 + 45.5 = -24.5
    assert series.total() == pytest.approx(-24.5)


def test_total_is_independent_of_input_order():
    series = CashFlowSeries(tuple(reversed(_settled())))
    # 45.5 + 30 - 100 = -24.5
    assert series.total() == pytest.approx(-24.5)


def test_total_counts_same_date_flows_separately():
    day = date(2020, 6, 30)
    series = CashFlowSeries(
        (
            _flow(day, -50.0, "call"),
            _flow(day, 20.0, "distribution"),
            _flow(day, 20.0, "distribution"),
        )
    )
    # -50 + 20 + 20 = -10
    assert series.total() == pytest.approx(-10.0)


def test_total_excludes_nav_by_default():
    mark = _flow(date(2022, 12, 31), 80.0, _nav_kind())
    series = CashFlowSeries(tuple(_settled() + [mark]))
    # -100 + 30 + 45.5 = -24.5; the 80 mark is excluded
    assert series.total() == pytest.approx(-24.5)


def test_total_explicit_false_excludes_nav():
    mark = _flow(date(2022, 12, 31), 80.0, _nav_kind())
    series = CashFlowSeries(tuple(_settled() + [mark]))
    # -100 + 30 + 45.5 = -24.5
    assert series.total(include_valuations=False) == pytest.approx(-24.5)


def test_total_includes_terminal_nav_when_requested():
    mark = _flow(date(2022, 12, 31), 80.0, _nav_kind())
    series = CashFlowSeries(tuple(_settled() + [mark]))
    # -100 + 30 + 45.5 + 80 = 55.5
    assert series.total(include_valuations=True) == pytest.approx(55.5)


@pytest.mark.parametrize("kind", sorted(VALUATION_KINDS))
def test_total_treats_every_valuation_kind_as_optional(kind):
    series = CashFlowSeries(
        (
            _flow(date(2020, 1, 1), -100.0, "call"),
            _flow(date(2021, 1, 1), 125.0, kind),
        )
    )
    # default: -100; with valuations: -100 + 125 = 25
    assert series.total() == pytest.approx(-100.0)
    assert series.total(include_valuations=True) == pytest.approx(25.0)


def test_total_of_only_valuations_is_zero_by_default():
    series = CashFlowSeries((_flow(date(2021, 1, 1), 125.0, _nav_kind()),))
    # no settled cash, so the sum is 0; with the mark it is 125
    assert series.total() == pytest.approx(0.0)
    assert series.total(include_valuations=True) == pytest.approx(125.0)


def test_total_empty_series_is_zero_float():
    result = CashFlowSeries().total()
    # empty sum = 0.0
    assert result == 0.0
    assert isinstance(result, float)
    assert CashFlowSeries().total(include_valuations=True) == 0.0


def test_total_uses_pre_translated_amounts_as_given():
    series = CashFlowSeries(
        (
            _flow(date(2020, 1, 1), -100.0, "call", "USD"),
            _flow(date(2021, 1, 1), 60.0, "distribution", "EUR"),
        ),
        currency="USD",
        pre_translated=True,
    )
    # already translated, so no conversion: -100 + 60 = -40
    assert series.total() == pytest.approx(-40.0)


def test_total_matches_numpy_sum_on_many_flows():
    amounts = np.arange(-50, 101, dtype=float) * 0.25
    series = CashFlowSeries(
        tuple(
            _flow(date(2020, 1, 1), float(a), "call" if a < 0 else "distribution")
            for a in amounts
        )
    )
    # 0.25 * (sum(-50..100) = 151 * 25 = 3775) = 943.75
    assert series.total() == pytest.approx(943.75)


def test_total_include_valuations_is_keyword_only():
    series = CashFlowSeries(tuple(_settled()))
    with pytest.raises(TypeError):
        series.total(True)


# LOOKS WRONG: include_valuations=True adds every VALUATION_KINDS record, I would expect only the terminal mark to count, because successive NAV marks restate the same holding and summing them double-counts it.
# LOOKS WRONG: the total is described as "required when computing a fund's IRR against terminal NAV", I would expect IRR to use the individual dated flows, because a single undated sum cannot determine a rate of return.
