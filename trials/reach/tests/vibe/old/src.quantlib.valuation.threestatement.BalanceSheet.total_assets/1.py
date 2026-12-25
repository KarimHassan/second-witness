import numpy as np
import pytest

from src.quantlib.valuation.threestatement import BalanceSheet


def make_sheet(
    period=0,
    cash=100.0,
    net_working_capital=50.0,
    ppe=300.0,
    revolver_balance=50.0,
    paid_in_capital=250.0,
    retained_earnings=150.0,
):
    return BalanceSheet(
        period=period,
        cash=cash,
        net_working_capital=net_working_capital,
        ppe=ppe,
        revolver_balance=revolver_balance,
        paid_in_capital=paid_in_capital,
        retained_earnings=retained_earnings,
    )


def test_total_assets_opening_balance_sheet():
    sheet = make_sheet()
    # 100 + 50 + 300 = 450
    assert sheet.total_assets == pytest.approx(450.0)


def test_total_assets_later_period():
    sheet = make_sheet(
        period=5,
        cash=220.0,
        net_working_capital=80.0,
        ppe=410.0,
        revolver_balance=0.0,
        paid_in_capital=250.0,
        retained_earnings=460.0,
    )
    # 220 + 80 + 410 = 710
    assert sheet.total_assets == pytest.approx(710.0)


def test_total_assets_fractional_values():
    sheet = make_sheet(
        cash=12.34,
        net_working_capital=56.78,
        ppe=90.12,
        revolver_balance=9.24,
        paid_in_capital=100.0,
        retained_earnings=50.0,
    )
    # 12.34 + 56.78 + 90.12 = 159.24
    assert sheet.total_assets == pytest.approx(159.24)


def test_total_assets_negative_net_working_capital_reduces_assets():
    sheet = make_sheet(
        cash=100.0,
        net_working_capital=-40.0,
        ppe=300.0,
        revolver_balance=10.0,
        paid_in_capital=250.0,
        retained_earnings=100.0,
    )
    # 100 + (-40) + 300 = 360
    assert sheet.total_assets == pytest.approx(360.0)


def test_total_assets_with_negative_retained_earnings():
    sheet = make_sheet(
        cash=20.0,
        net_working_capital=30.0,
        ppe=150.0,
        revolver_balance=25.0,
        paid_in_capital=250.0,
        retained_earnings=-75.0,
    )
    # 20 + 30 + 150 = 200
    assert sheet.total_assets == pytest.approx(200.0)


@pytest.mark.parametrize(
    "revolver_balance, retained_earnings",
    [
        (0.0, 200.0),
        (50.0, 150.0),
        (275.0, -75.0),
    ],
)
def test_total_assets_does_not_depend_on_financing_mix(revolver_balance, retained_earnings):
    sheet = make_sheet(revolver_balance=revolver_balance, retained_earnings=retained_earnings)
    # 100 + 50 + 300 = 450
    assert sheet.total_assets == pytest.approx(450.0)


@pytest.mark.parametrize(
    "cash, net_working_capital, ppe, expected",
    [
        (101.0, 50.0, 300.0, 451.0),  # 101 + 50 + 300 = 451
        (100.0, 57.0, 300.0, 457.0),  # 100 + 57 + 300 = 457
        (100.0, 50.0, 313.0, 463.0),  # 100 + 50 + 313 = 463
    ],
)
def test_total_assets_includes_each_asset_line_once(cash, net_working_capital, ppe, expected):
    sheet = make_sheet(cash=cash, net_working_capital=net_working_capital, ppe=ppe)
    assert sheet.total_assets == pytest.approx(expected)


def test_total_assets_large_values():
    sheet = make_sheet(
        cash=1.5e12,
        net_working_capital=2.5e11,
        ppe=3.0e12,
        revolver_balance=7.5e11,
        paid_in_capital=2.0e12,
        retained_earnings=2.0e12,
    )
    # 1.5e12 + 0.25e12 + 3.0e12 = 4.75e12
    assert sheet.total_assets == pytest.approx(4.75e12)


def test_total_assets_accepts_numpy_scalars():
    sheet = make_sheet(
        cash=np.float64(100.0),
        net_working_capital=np.float64(50.0),
        ppe=np.float64(300.0),
    )
    # 100 + 50 + 300 = 450
    assert sheet.total_assets == pytest.approx(450.0)
