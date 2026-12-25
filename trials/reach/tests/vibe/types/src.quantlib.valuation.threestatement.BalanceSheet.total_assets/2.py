import numpy as np
import pytest

from src.quantlib.valuation.threestatement import BalanceSheet


def make_sheet(**overrides):
    values = dict(
        period=1,
        cash=100.0,
        net_working_capital=250.0,
        ppe=600.0,
        revolver_balance=75.0,
        paid_in_capital=500.0,
        retained_earnings=375.0,
    )
    values.update(overrides)
    return BalanceSheet(**values)


def test_total_assets_is_sum_of_cash_nwc_and_ppe():
    sheet = make_sheet()
    # 100 + 250 + 600 = 950
    assert sheet.total_assets == pytest.approx(950.0)


def test_total_assets_on_opening_balance_sheet():
    sheet = make_sheet(period=0, cash=40.0, net_working_capital=60.0, ppe=200.0)
    # 40 + 60 + 200 = 300
    assert sheet.total_assets == pytest.approx(300.0)


def test_total_assets_with_negative_net_working_capital():
    sheet = make_sheet(cash=100.0, net_working_capital=-250.0, ppe=600.0)
    # 100 + (-250) + 600 = 450
    assert sheet.total_assets == pytest.approx(450.0)


def test_total_assets_with_fractional_values():
    sheet = make_sheet(cash=12.34, net_working_capital=56.78, ppe=90.12)
    # 12.34 + 56.78 + 90.12 = 159.24
    assert sheet.total_assets == pytest.approx(159.24)


def test_total_assets_with_large_values():
    sheet = make_sheet(cash=1.5e12, net_working_capital=2.25e12, ppe=3.0e12)
    # 1.5e12 + 2.25e12 + 3.0e12 = 6.75e12
    assert sheet.total_assets == pytest.approx(6.75e12)


def test_total_assets_ignores_liability_equity_and_period_fields():
    sheet = make_sheet(
        period=7,
        revolver_balance=9999.0,
        paid_in_capital=8888.0,
        retained_earnings=-7777.0,
    )
    # 100 + 250 + 600 = 950; the other fields are not assets
    assert sheet.total_assets == pytest.approx(950.0)


def test_total_assets_each_component_counts_once():
    sheet = make_sheet(cash=1.0, net_working_capital=10.0, ppe=100.0)
    # 1 + 10 + 100 = 111
    assert sheet.total_assets == pytest.approx(111.0)


def test_total_assets_with_numpy_scalar_inputs():
    sheet = make_sheet(
        cash=np.float64(10.5),
        net_working_capital=np.float64(20.25),
        ppe=np.float64(30.0),
    )
    # 10.5 + 20.25 + 30.0 = 60.75
    assert sheet.total_assets == pytest.approx(60.75)
