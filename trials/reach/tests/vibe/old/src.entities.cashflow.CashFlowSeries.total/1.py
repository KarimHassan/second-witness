# CashFlow's signature is not in the outline. This assumes CashFlow(date=, amount=, kind=, currency=).
from datetime import date

import numpy as np
import pytest

from src.entities.cashflow import VALUATION_KINDS, CashFlow, CashFlowSeries

# The documented valuation kind "NAV", in whatever letter case the library uses.
NAV = next(k for k in VALUATION_KINDS if str(k).lower() == "nav")


def _flow(day, amount, kind, currency="USD"):
    return CashFlow(date=day, amount=amount, kind=kind, currency=currency)


def _fund_series():
    return CashFlowSeries(
        flows=(
            _flow(date(2020, 1, 15), -1000.0, "call"),
            _flow(date(2021, 6, 30), 250.0, "distribution"),
            _flow(date(2022, 3, 31), 400.0, "distribution"),
            _flow(date(2022, 12, 31), 900.0, NAV),
        )
    )


def test_total_excludes_nav_by_default():
    # -1000 + 250 + 400 = -350
    assert _fund_series().total() == pytest.approx(-350.0)


def test_total_explicit_false_excludes_nav():
    # -1000 + 250 + 400 = -350
    assert _fund_series().total(include_valuations=False) == pytest.approx(-350.0)


def test_total_includes_nav_when_requested():
    # -1000 + 250 + 400 + 900 = 550
    assert _fund_series().total(include_valuations=True) == pytest.approx(550.0)


def test_total_preserves_negative_sign():
    series = CashFlowSeries(
        flows=(
            _flow(date(2020, 1, 1), -300.0, "call"),
            _flow(date(2020, 2, 1), -200.0, "call"),
        )
    )
    # -300 + -200 = -500
    assert series.total() == pytest.approx(-500.0)


def test_total_with_fractional_amounts():
    series = CashFlowSeries(
        flows=(
            _flow(date(2020, 1, 1), -100.10, "call"),
            _flow(date(2020, 2, 1), 40.25, "distribution"),
            _flow(date(2020, 3, 1), 70.40, "distribution"),
        )
    )
    # -100.10 + 40.25 + 70.40 = 10.55
    assert series.total() == pytest.approx(10.55)


def test_total_counts_every_same_day_flow():
    series = CashFlowSeries(
        flows=(
            _flow(date(2020, 1, 1), -500.0, "call"),
            _flow(date(2020, 1, 1), 125.0, "distribution"),
            _flow(date(2020, 1, 1), 125.0, "distribution"),
        )
    )
    # -500 + 125 + 125 = -250
    assert series.total() == pytest.approx(-250.0)


def test_total_does_not_depend_on_input_order():
    flows = (
        _flow(date(2022, 12, 31), 900.0, NAV),
        _flow(date(2021, 6, 30), 250.0, "distribution"),
        _flow(date(2020, 1, 15), -1000.0, "call"),
    )
    series = CashFlowSeries(flows=flows)
    # -1000 + 250 = -750
    assert series.total() == pytest.approx(-750.0)
    # -1000 + 250 + 900 = 150
    assert series.total(include_valuations=True) == pytest.approx(150.0)


def test_total_of_empty_series_is_zero():
    series = CashFlowSeries()
    # no flows = 0.0
    assert series.total() == 0.0
    # no flows = 0.0
    assert series.total(include_valuations=True) == 0.0


def test_total_of_only_valuations_is_zero_by_default():
    series = CashFlowSeries(flows=(_flow(date(2022, 12, 31), 900.0, NAV),))
    # no settled cash = 0.0
    assert series.total() == pytest.approx(0.0)
    # the single mark = 900
    assert series.total(include_valuations=True) == pytest.approx(900.0)


def test_total_of_pre_translated_series():
    series = CashFlowSeries(
        flows=(
            _flow(date(2020, 1, 1), -100.0, "call", currency="EUR"),
            _flow(date(2021, 1, 1), 160.0, "distribution", currency="USD"),
        ),
        currency="USD",
        pre_translated=True,
    )
    # amounts are asserted already translated: -100 + 160 = 60
    assert series.total() == pytest.approx(60.0)


def test_total_of_many_flows_matches_arithmetic_series():
    amounts = np.arange(1, 101, dtype=float)
    series = CashFlowSeries(
        flows=tuple(_flow(date(2020, 1, 1), float(a), "distribution") for a in amounts)
    )
    # 100 * 101 / 2 = 5050
    assert series.total() == pytest.approx(5050.0)


def test_total_does_not_modify_series():
    series = _fund_series()
    series.total()
    # -1000 + 250 + 400 + 900 = 550, so the NAV record is still present
    assert series.total(include_valuations=True) == pytest.approx(550.0)
    assert series.amounts() == (-1000.0, 250.0, 400.0, 900.0)


def test_total_include_valuations_is_keyword_only():
    with pytest.raises(TypeError):
        _fund_series().total(True)


# NOT SETTLED: with NAV marks on several dates, `include_valuations=True` literally adds them all, but IRR "against terminal NAV" needs only the last; should earlier marks be included in the total?
