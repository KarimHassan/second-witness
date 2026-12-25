import numpy as np
import pytest

from src.quantlib.valuation.threestatement import BalanceSheet


def make_sheet(**overrides):
    values = {
        "period": 1,
        "cash": 100.0,
        "net_working_capital": 50.0,
        "ppe": 400.0,
        "revolver_balance": 75.0,
        "paid_in_capital": 300.0,
        "retained_earnings": 175.0,
    }
    values.update(overrides)
    return BalanceSheet(**values)


def test_total_assets_sums_cash_nwc_and_ppe():
    sheet = make_sheet()
    # 100 + 50 + 400 = 550
    assert sheet.total_assets == pytest.approx(550.0)


def test_total_assets_opening_balance_sheet():
    sheet = make_sheet(period=0, cash=20.0, net_working_capital=35.0, ppe=145.0)
    # 20 + 35 + 145 = 200
    assert sheet.total_assets == pytest.approx(200.0)


def test_total_assets_negative_net_working_capital_reduces_total():
    sheet = make_sheet(cash=80.0, net_working_capital=-120.0, ppe=500.0)
    # 80 + (-120) + 500 = 460
    assert sheet.total_assets == pytest.approx(460.0)


def test_total_assets_fractional_values():
    sheet = make_sheet(cash=0.1, net_working_capital=0.2, ppe=0.3)
    # 0.1 + 0.2 + 0.3 = 0.6
    assert sheet.total_assets == pytest.approx(0.6)


def test_total_assets_large_values():
    sheet = make_sheet(cash=1.5e12, net_working_capital=2.5e11, ppe=3.25e12)
    # 1.5e12 + 0.25e12 + 3.25e12 = 5.0e12
    assert sheet.total_assets == pytest.approx(5.0e12)


@pytest.mark.parametrize(
    "field, expected",
    [
        ("cash", 560.0),  # (100 + 10) + 50 + 400 = 560
        ("net_working_capital", 560.0),  # 100 + (50 + 10) + 400 = 560
        ("ppe", 560.0),  # 100 + 50 + (400 + 10) = 560
    ],
)
def test_total_assets_includes_each_asset_line_once(field, expected):
    base = {"cash": 100.0, "net_working_capital": 50.0, "ppe": 400.0}
    sheet = make_sheet(**{field: base[field] + 10.0})
    assert sheet.total_assets == pytest.approx(expected)


@pytest.mark.parametrize(
    "field",
    ["period", "revolver_balance", "paid_in_capital", "retained_earnings"],
)
def test_total_assets_ignores_non_asset_fields(field):
    sheet = make_sheet(**{field: 999})
    # 100 + 50 + 400 = 550, unaffected by the changed field
    assert sheet.total_assets == pytest.approx(550.0)


def test_total_assets_not_forced_to_match_liabilities_and_equity():
    sheet = make_sheet(revolver_balance=1.0, paid_in_capital=2.0, retained_earnings=-3.0)
    # 100 + 50 + 400 = 550, computed from the asset lines only
    assert sheet.total_assets == pytest.approx(550.0)


def test_total_assets_with_numpy_scalars():
    sheet = make_sheet(
        cash=np.float64(12.5),
        net_working_capital=np.float64(-2.5),
        ppe=np.float64(90.0),
    )
    # 12.5 - 2.5 + 90 = 100
    assert sheet.total_assets == pytest.approx(100.0)


# LOOKS WRONG: "Every field is a rollforward, never an input", I would expect this to apply only to periods after 0, because the same docstring says the period=0 balance sheet is supplied by the caller.
