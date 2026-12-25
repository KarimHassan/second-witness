import math

import numpy as np
import pytest

from src.projects.evidence_models import breakeven_fee_bps


def test_basic_value_with_default_position_size():
    # ln(1.12) / (2 * 100 * 1.0) * 10000 = 0.1133286853 / 200 * 10000 = 5.6664342654
    assert breakeven_fee_bps(0.12, 100) == pytest.approx(5.666434265350, rel=1e-9)


def test_fractional_position_size():
    # ln(1.5) / (2 * 50 * 0.25) * 10000 = 0.4054651081 / 25 * 10000 = 162.1860432433
    assert breakeven_fee_bps(0.5, 50, 0.25) == pytest.approx(162.186043243266, rel=1e-9)


def test_half_position_size():
    # ln(1.12) / (2 * 100 * 0.5) * 10000 = 0.1133286853 / 100 * 10000 = 11.3328685307
    assert breakeven_fee_bps(0.12, 100, 0.5) == pytest.approx(11.332868530700, rel=1e-9)


def test_single_round_trip_doubling():
    # ln(2) / (2 * 1 * 1.0) * 10000 = 0.6931471806 / 2 * 10000 = 3465.7359027997
    assert breakeven_fee_bps(1.0, 1) == pytest.approx(3465.735902799726, rel=1e-9)


def test_none_position_size_equals_one():
    # ln(1.2) / (2 * 10 * 1.0) * 10000 = 0.1823215568 / 20 * 10000 = 91.1607783970
    assert breakeven_fee_bps(0.2, 10, None) == pytest.approx(91.160778396977, rel=1e-9)
    assert breakeven_fee_bps(0.2, 10, 1.0) == pytest.approx(91.160778396977, rel=1e-9)


def test_keyword_arguments():
    # ln(1.2) / (2 * 10 * 0.5) * 10000 = 0.1823215568 / 10 * 10000 = 182.3215567940
    result = breakeven_fee_bps(gross_return=0.2, trades=10, position_size=0.5)
    assert result == pytest.approx(182.321556793955, rel=1e-9)


def test_zero_return_gives_zero_fee():
    # ln(1) / (2 * 10 * 1.0) * 10000 = 0
    assert breakeven_fee_bps(0.0, 10) == pytest.approx(0.0, abs=1e-12)


def test_loss_gives_negative_breakeven():
    # ln(0.9) / (2 * 10 * 1.0) * 10000 = -0.1053605157 / 20 * 10000 = -52.6802578289
    assert breakeven_fee_bps(-0.1, 10) == pytest.approx(-52.680257828913, rel=1e-9)


def test_return_just_above_total_loss_is_usable():
    # ln(1e-6) / (2 * 1 * 1.0) * 10000 = -13.8155105580 / 2 * 10000 = -69077.5527898
    assert breakeven_fee_bps(-0.999999, 1) == pytest.approx(-69077.5527898, rel=1e-6)


def test_numpy_scalar_inputs():
    # ln(1.12) / (2 * 100 * 0.5) * 10000 = 11.3328685307
    result = breakeven_fee_bps(np.float64(0.12), np.int64(100), np.float64(0.5))
    assert result == pytest.approx(11.332868530700, rel=1e-9)


@pytest.mark.parametrize("trades", [0, -1, -100])
def test_non_positive_trades_returns_none(trades):
    assert breakeven_fee_bps(0.12, trades) is None


@pytest.mark.parametrize("gross_return", [-1.0, -1.5, -10.0])
def test_return_at_or_below_total_loss_returns_none(gross_return):
    assert breakeven_fee_bps(gross_return, 10) is None


@pytest.mark.parametrize("position_size", [0.0, -0.5, -1.0])
def test_non_positive_position_size_returns_none(position_size):
    assert breakeven_fee_bps(0.12, 10, position_size) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_gross_return_returns_none(bad):
    assert breakeven_fee_bps(float(bad), 10) is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_position_size_returns_none(bad):
    assert breakeven_fee_bps(0.12, 10, bad) is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_trades_returns_none(bad):
    assert breakeven_fee_bps(0.12, bad) is None


# LOOKS WRONG: ln(1 + gross_return) / (2 * trades * position_size) is called an identity, I would expect it to be labelled an approximation, because with a proportional fee f charged on each side, (1 + g) * (1 - position_size * f)^(2 * trades) = 1 gives f = (1 - (1 + g)^(-1 / (2 * trades))) / position_size, which matches it only for small fees.
