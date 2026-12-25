import numpy as np
import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries


def _flow(day, amount, kind, currency="USD"):
    return CashFlow(date=day, amount=amount, kind=kind, currency=currency)


def test_total_of_empty_series_is_zero():
    series = CashFlowSeries()
    assert series.total() == 0.0  # no flows
    assert series.total(include_valuations=True) == 0.0  # no flows


def test_total_sums_signed_amounts():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-15", -1000.0, "capital_call"),
            _flow("2021-03-01", 250.0, "distribution"),
            _flow("2022-06-30", 900.0, "distribution"),
        )
    )
    # -1000 + 250 + 900 = 150
    assert series.total() == pytest.approx(150.0)


def test_total_can_be_negative():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-15", -500.0, "capital_call"),
            _flow("2020-07-15", -300.0, "capital_call"),
            _flow("2021-01-15", 100.0, "distribution"),
        )
    )
    # -500 - 300 + 100 = -700
    assert series.total() == pytest.approx(-700.0)


def test_total_excludes_nav_by_default():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-15", -1000.0, "capital_call"),
            _flow("2021-03-01", 200.0, "distribution"),
            _flow("2021-12-31", 1100.0, "nav"),
        )
    )
    # -1000 + 200 = -800 (NAV left out)
    assert series.total() == pytest.approx(-800.0)


def test_total_explicit_false_excludes_nav():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-15", -400.0, "capital_call"),
            _flow("2020-12-31", 450.0, "nav"),
        )
    )
    # only the call: -400
    assert series.total(include_valuations=False) == pytest.approx(-400.0)


def test_total_includes_nav_when_requested():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-15", -1000.0, "capital_call"),
            _flow("2021-03-01", 200.0, "distribution"),
            _flow("2021-12-31", 1100.0, "nav"),
        )
    )
    # -1000 + 200 + 1100 = 300
    assert series.total(include_valuations=True) == pytest.approx(300.0)


def test_total_of_only_nav_is_zero_by_default():
    series = CashFlowSeries(flows=(_flow("2021-12-31", 750.0, "nav"),))
    assert series.total() == 0.0  # the only record is a mark
    assert series.total(include_valuations=True) == pytest.approx(750.0)  # 750


def test_total_counts_every_same_day_flow():
    series = CashFlowSeries(
        flows=(
            _flow("2021-05-01", -100.0, "capital_call"),
            _flow("2021-05-01", 40.0, "distribution"),
            _flow("2021-05-01", 40.0, "distribution"),
        )
    )
    # -100 + 40 + 40 = -20 (identical records are not merged)
    assert series.total() == pytest.approx(-20.0)


def test_total_does_not_depend_on_input_order():
    flows = (
        _flow("2022-01-01", 70.0, "coupon"),
        _flow("2020-01-01", -100.0, "capital_call"),
        _flow("2021-01-01", 55.0, "distribution"),
    )
    # 70 - 100 + 55 = 25
    assert CashFlowSeries(flows=flows).total() == pytest.approx(25.0)
    assert CashFlowSeries(flows=flows[::-1]).total() == pytest.approx(25.0)


def test_total_of_pre_translated_series_adds_amounts_without_conversion():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-01", -100.0, "capital_call", "USD"),
            _flow("2021-01-01", 130.0, "distribution", "EUR"),
        ),
        currency="USD",
        pre_translated=True,
    )
    # amounts are asserted to be in USD already: -100 + 130 = 30
    assert series.total() == pytest.approx(30.0)


def test_total_of_many_fractional_amounts():
    series = CashFlowSeries(
        flows=tuple(_flow("2021-01-01", 0.1, "coupon") for _ in range(1000))
    )
    # 1000 * 0.1 = 100
    np.testing.assert_allclose(series.total(), 100.0, rtol=1e-12)


def test_total_of_filtered_series():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-01", -100.0, "capital_call"),
            _flow("2021-01-01", 30.0, "distribution"),
            _flow("2022-01-01", 45.0, "distribution"),
        )
    )
    # 30 + 45 = 75
    assert series.filter("distribution").total() == pytest.approx(75.0)


def test_total_does_not_modify_series():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-01", -100.0, "capital_call"),
            _flow("2021-01-01", 120.0, "nav"),
        )
    )
    series.total()
    # both records remain; -100 + 120 = 20
    assert series.amounts() == (-100.0, 120.0)
    assert series.total(include_valuations=True) == pytest.approx(20.0)


def test_total_include_valuations_is_keyword_only():
    series = CashFlowSeries(flows=(_flow("2021-01-01", 10.0, "coupon"),))
    with pytest.raises(TypeError):
        series.total(True)


# LOOKS WRONG: include_valuations=True sums every valuation record, but I would expect only the terminal mark to count, because successive NAVs restate the same holding and adding them double counts it.
# LOOKS WRONG: including valuations is said to be "required when computing a fund's IRR", but I would expect IRR to use the individual dated flows, because a scalar total discards the dates IRR depends on.

# NOT SETTLED: VALUATION_KINDS is named but only NAV is given as an example; which other kind labels are treated as valuation marks and excluded by default?
