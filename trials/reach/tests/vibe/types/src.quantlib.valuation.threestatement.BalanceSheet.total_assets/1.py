import dataclasses

import numpy as np
import pytest

from src.quantlib.valuation.threestatement import BalanceSheet


def make_sheet(**overrides):
    fields = {
        "period": 1,
        "cash": 100.0,
        "net_working_capital": 250.0,
        "ppe": 650.0,
        "revolver_balance": 80.0,
        "paid_in_capital": 500.0,
        "retained_earnings": 420.0,
    }
    fields.update(overrides)
    return BalanceSheet(**fields)


def test_total_assets_sums_cash_nwc_and_ppe():
    sheet = make_sheet()
    # 100 + 250 + 650 = 1000
    assert sheet.total_assets == pytest.approx(1000.0)


def test_total_assets_opening_period():
    sheet = make_sheet(period=0, cash=10.0, net_working_capital=20.0, ppe=30.0)
    # 10 + 20 + 30 = 60
    assert sheet.total_assets == pytest.approx(60.0)


def test_total_assets_fractional_values():
    sheet = make_sheet(cash=12.34, net_working_capital=56.78, ppe=90.12)
    # 12.34 + 56.78 + 90.12 = 159.24
    assert sheet.total_assets == pytest.approx(159.24)


def test_total_assets_negative_net_working_capital_reduces_total():
    sheet = make_sheet(cash=100.0, net_working_capital=-40.0, ppe=300.0)
    # 100 + (-40) + 300 = 360
    assert sheet.total_assets == pytest.approx(360.0)


def test_total_assets_large_values():
    sheet = make_sheet(cash=2.5e11, net_working_capital=1.5e11, ppe=6.0e11)
    # 2.5e11 + 1.5e11 + 6.0e11 = 1.0e12
    assert sheet.total_assets == pytest.approx(1.0e12)


def test_total_assets_ignores_liability_and_equity_fields():
    sheet = make_sheet(
        revolver_balance=9999.0,
        paid_in_capital=7777.0,
        retained_earnings=-5555.0,
    )
    # 100 + 250 + 650 = 1000, regardless of the financing side
    assert sheet.total_assets == pytest.approx(1000.0)


def test_total_assets_does_not_depend_on_period():
    early = make_sheet(period=1)
    late = make_sheet(period=10)
    # both: 100 + 250 + 650 = 1000
    assert early.total_assets == pytest.approx(1000.0)
    assert late.total_assets == pytest.approx(1000.0)


def test_total_assets_reflects_replaced_fields():
    sheet = make_sheet()
    updated = dataclasses.replace(sheet, cash=175.0)
    # 175 + 250 + 650 = 1075
    assert updated.total_assets == pytest.approx(1075.0)
    # original: 100 + 250 + 650 = 1000
    assert sheet.total_assets == pytest.approx(1000.0)


def test_total_assets_random_inputs():
    rng = np.random.default_rng(12345)
    for _ in range(50):
        cash = float(rng.uniform(0.0, 1e6))
        nwc = float(rng.uniform(-1e5, 1e6))
        ppe = float(rng.uniform(0.0, 1e6))
        sheet = make_sheet(cash=cash, net_working_capital=nwc, ppe=ppe)
        # expected = cash + net_working_capital + ppe
        assert sheet.total_assets == pytest.approx(cash + nwc + ppe)
