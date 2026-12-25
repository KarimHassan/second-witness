import numpy as np
import pytest

from src.projects.evidence_models import breakeven_fee_bps


def test_documented_identity_full_position():
    # ln(1.12) = 0.11332868530700317; / (2*10*1.0) * 10000 = 56.66434265350158
    assert breakeven_fee_bps(0.12, 10, 1.0) == pytest.approx(56.66434265350158, rel=1e-12)


def test_position_size_omitted_means_full_capital():
    # ln(1.12) / (2*10*1.0) * 10000 = 56.66434265350158
    assert breakeven_fee_bps(0.12, 10) == pytest.approx(56.66434265350158, rel=1e-12)


def test_position_size_none_means_full_capital():
    # ln(1.12) / (2*10*1.0) * 10000 = 56.66434265350158
    assert breakeven_fee_bps(0.12, 10, None) == pytest.approx(56.66434265350158, rel=1e-12)


def test_half_position_doubles_breakeven_fee():
    # ln(1.12) / (2*10*0.5) * 10000 = 113.32868530700317
    assert breakeven_fee_bps(0.12, 10, 0.5) == pytest.approx(113.32868530700317, rel=1e-12)


def test_single_round_trip_doubling():
    # ln(2) = 0.6931471805599453; / (2*1*1) * 10000 = 3465.7359027997265
    assert breakeven_fee_bps(1.0, 1) == pytest.approx(3465.7359027997265, rel=1e-12)


def test_small_position_many_trades():
    # ln(1.21) = 0.1906203596086497; / (2*100*0.1) * 10000 = 95.31017980432485
    assert breakeven_fee_bps(0.21, 100, 0.1) == pytest.approx(95.31017980432485, rel=1e-12)


def test_leveraged_position_follows_identity():
    # ln(1.5) = 0.4054651081081644; / (2*4*2.0) * 10000 = 253.41569256760275
    assert breakeven_fee_bps(0.5, 4, 2.0) == pytest.approx(253.41569256760275, rel=1e-12)


def test_loss_above_minus_100_percent_gives_negative_fee():
    # ln(0.8) = -0.2231435513142097; / (2*5*1) * 10000 = -223.1435513142097
    assert breakeven_fee_bps(-0.2, 5) == pytest.approx(-223.1435513142097, rel=1e-12)


def test_zero_return_gives_zero_fee():
    # ln(1.0) = 0; 0 / (2*7*1) * 10000 = 0
    assert breakeven_fee_bps(0.0, 7) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("trades", [0, -1, -10])
def test_zero_or_negative_trades_returns_none(trades):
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


# LOOKS WRONG: the formula is called an "identity" for the breakeven fee, I would expect "first-order approximation" (or a stated exponential fee model), because a proportional fee f per side breaks even at (1+gross_return)*(1-position_size*f)^(2*trades) = 1, which differs from ln(1+gross_return)/(2*trades*position_size).
