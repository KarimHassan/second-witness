from datetime import date

import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries


def flow(day, amount, kind, currency="USD"):
    return CashFlow(date=day, amount=amount, kind=kind, currency=currency)


def fund_series():
    return CashFlowSeries(
        flows=(
            flow(date(2020, 1, 15), -1000.0, "capital_call"),
            flow(date(2021, 6, 30), 250.0, "distribution"),
            flow(date(2022, 12, 31), 900.0, "nav"),
        )
    )


def test_total_empty_series_is_zero():
    result = CashFlowSeries().total()
    assert result == 0.0  # no flows
    assert isinstance(result, float)


def test_total_empty_series_with_valuations_is_zero():
    assert CashFlowSeries().total(include_valuations=True) == 0.0  # no flows


def test_total_sums_signed_amounts():
    series = CashFlowSeries(
        flows=(
            flow(date(2020, 1, 1), -500.0, "capital_call"),
            flow(date(2020, 7, 1), 40.0, "coupon"),
            flow(date(2021, 1, 1), 610.0, "distribution"),
        )
    )
    assert series.total() == pytest.approx(150.0)  # -500 + 40 + 610


def test_total_can_be_negative():
    series = CashFlowSeries(
        flows=(
            flow(date(2020, 1, 1), -800.0, "capital_call"),
            flow(date(2020, 7, 1), 100.0, "distribution"),
        )
    )
    assert series.total() == pytest.approx(-700.0)  # -800 + 100


def test_total_excludes_nav_by_default():
    assert fund_series().total() == pytest.approx(-750.0)  # -1000 + 250


def test_total_explicit_false_excludes_nav():
    result = fund_series().total(include_valuations=False)
    assert result == pytest.approx(-750.0)  # -1000 + 250


def test_total_includes_nav_when_requested():
    result = fund_series().total(include_valuations=True)
    assert result == pytest.approx(150.0)  # -1000 + 250 + 900


def test_total_only_valuation_is_zero_by_default():
    series = CashFlowSeries(flows=(flow(date(2022, 12, 31), 900.0, "nav"),))
    assert series.total() == 0.0  # the only record is a mark, so nothing is summed


def test_total_only_valuation_when_included():
    series = CashFlowSeries(flows=(flow(date(2022, 12, 31), 900.0, "nav"),))
    assert series.total(include_valuations=True) == pytest.approx(900.0)  # 900


def test_total_keeps_all_same_date_flows():
    day = date(2021, 3, 1)
    series = CashFlowSeries(
        flows=(
            flow(day, -300.0, "capital_call"),
            flow(day, 120.0, "distribution"),
            flow(day, 120.0, "distribution"),
        )
    )
    assert series.total() == pytest.approx(-60.0)  # -300 + 120 + 120


def test_total_is_independent_of_input_order():
    series = CashFlowSeries(
        flows=(
            flow(date(2022, 1, 1), 70.0, "distribution"),
            flow(date(2020, 1, 1), -100.0, "capital_call"),
            flow(date(2021, 1, 1), 5.0, "coupon"),
        )
    )
    assert series.total() == pytest.approx(-25.0)  # 70 - 100 + 5


def test_total_fractional_amounts():
    series = CashFlowSeries(
        flows=(
            flow(date(2020, 1, 1), 0.1, "coupon"),
            flow(date(2020, 2, 1), 0.2, "coupon"),
            flow(date(2020, 3, 1), 0.3, "coupon"),
        )
    )
    assert series.total() == pytest.approx(0.6)  # 0.1 + 0.2 + 0.3


def test_total_pre_translated_mixed_currency_codes():
    series = CashFlowSeries(
        flows=(
            flow(date(2020, 1, 1), -200.0, "capital_call", "EUR"),
            flow(date(2021, 1, 1), 260.0, "distribution", "USD"),
        ),
        currency="USD",
        pre_translated=True,
    )
    # amounts are asserted already in USD, so no conversion: -200 + 260
    assert series.total() == pytest.approx(60.0)


def test_total_does_not_modify_series():
    series = fund_series()
    series.total()
    series.total(include_valuations=True)
    assert series.amounts() == (-1000.0, 250.0, 900.0)  # inputs in date order


# LOOKS WRONG: include_valuations=True sums all VALUATION_KINDS records "as required" for IRR against terminal NAV, but I would expect only the terminal mark to count, since adding interim NAVs would count the same holding repeatedly.
