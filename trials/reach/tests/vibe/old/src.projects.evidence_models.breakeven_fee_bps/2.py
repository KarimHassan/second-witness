import numpy as np
import pytest

from src.projects.evidence_models import breakeven_fee_bps


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=1e-12)


def test_documented_example_return_full_position():
    # ln(1.12) = 0.11332868530700317; / (2*10*1) = 0.005666434265350159; * 1e4
    assert breakeven_fee_bps(0.12, 10, 1.0) == approx(56.66434265350159)


def test_position_size_omitted_means_full_capital():
    # ln(1.12) / (2*10*1.0) * 1e4 = 56.66434265350159
    assert breakeven_fee_bps(0.12, 10) == approx(56.66434265350159)


def test_position_size_none_means_full_capital():
    # ln(1.12) / (2*10*1.0) * 1e4 = 56.66434265350159
    assert breakeven_fee_bps(0.12, 10, None) == approx(56.66434265350159)


def test_half_position_doubles_breakeven_fee():
    # ln(1.12) / (2*10*0.5) * 1e4 = 0.11332868530700317 / 10 * 1e4
    assert breakeven_fee_bps(0.12, 10, 0.5) == approx(113.32868530700317)


def test_quarter_position_many_trades():
    # ln(1.5) = 0.4054651081081644; / (2*100*0.25 = 50) * 1e4
    assert breakeven_fee_bps(0.5, 100, 0.25) == approx(81.09302162163288)


def test_large_return_small_position():
    # ln(10) = 2.302585092994046; / (2*1000*0.1 = 200) * 1e4
    assert breakeven_fee_bps(9.0, 1000, 0.1) == approx(115.1292546497023)


def test_log_return_of_one_single_trade():
    # ln(1 + (e - 1)) = 1; / (2*1*1) * 1e4 = 5000
    assert breakeven_fee_bps(float(np.e - 1.0), 1) == approx(5000.0)


def test_keyword_arguments_match_documented_names():
    # ln(1.12) / (2*10*0.5) * 1e4 = 113.32868530700317
    result = breakeven_fee_bps(gross_return=0.12, trades=10, position_size=0.5)
    assert result == approx(113.32868530700317)


def test_zero_return_gives_zero_fee():
    # ln(1) / (2*10*1) * 1e4 = 0
    assert breakeven_fee_bps(0.0, 10) == approx(0.0)


def test_loss_above_minus_100_percent_gives_negative_fee():
    # ln(0.8) = -0.22314355131420976; / (2*5*1 = 10) * 1e4
    assert breakeven_fee_bps(-0.2, 5) == approx(-223.14355131420976)


@pytest.mark.parametrize("trades", [0, -1, -10])
def test_non_positive_trades_returns_none(trades):
    assert breakeven_fee_bps(0.12, trades) is None


@pytest.mark.parametrize("gross_return", [-1.0, -1.5, -10.0])
def test_return_at_or_below_minus_100_percent_returns_none(gross_return):
    assert breakeven_fee_bps(gross_return, 10) is None


@pytest.mark.parametrize("position_size", [0.0, -0.5, -1.0])
def test_non_positive_position_size_returns_none(position_size):
    assert breakeven_fee_bps(0.12, 10, position_size) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_gross_return_returns_none(bad):
    assert breakeven_fee_bps(float(bad), 10) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_trades_returns_none(bad):
    assert breakeven_fee_bps(0.12, float(bad)) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_position_size_returns_none(bad):
    assert breakeven_fee_bps(0.12, 10, float(bad)) is None


# LOOKS WRONG: the formula ln(1+R)/(2*trades*size) is called an identity, but if each round trip multiplies equity by (1 - 2*size*fee), the exact breakeven is (1 - (1+R)**(-1/trades))/(2*size), because the stated formula is exact only for fees compounded as exp(-2*size*fee) and otherwise is an approximation.
