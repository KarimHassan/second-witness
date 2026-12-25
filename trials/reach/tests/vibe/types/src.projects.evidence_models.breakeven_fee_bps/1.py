import math

import numpy as np
import pytest

from src.projects.evidence_models import breakeven_fee_bps


def test_basic_value_with_full_capital():
    # ln(1.12) / (2 * 10 * 1.0) * 10_000 = 0.1133286853 / 20 * 10_000 = 56.6643426535
    assert breakeven_fee_bps(0.12, 10, 1.0) == pytest.approx(56.6643426535, rel=1e-9)


def test_omitted_position_size_means_full_capital():
    # ln(1.12) / (2 * 10 * 1.0) * 10_000 = 56.6643426535
    assert breakeven_fee_bps(0.12, 10) == pytest.approx(56.6643426535, rel=1e-9)


def test_explicit_none_position_size_means_full_capital():
    # ln(1.12) / (2 * 10 * 1.0) * 10_000 = 56.6643426535
    assert breakeven_fee_bps(0.12, 10, None) == pytest.approx(56.6643426535, rel=1e-9)


def test_fractional_position_size():
    # ln(1.5) / (2 * 100 * 0.25) * 10_000 = 0.4054651081 / 50 * 10_000 = 81.0930216216
    assert breakeven_fee_bps(0.5, 100, 0.25) == pytest.approx(81.0930216216, rel=1e-9)


def test_single_trade_doubling():
    # ln(2) / (2 * 1 * 1.0) * 10_000 = 0.6931471806 / 2 * 10_000 = 3465.7359028
    assert breakeven_fee_bps(1.0, 1) == pytest.approx(3465.7359028, rel=1e-9)


def test_position_size_above_one_follows_identity():
    # ln(1.2) / (2 * 4 * 2.0) * 10_000 = 0.1823215568 / 16 * 10_000 = 113.950972996
    assert breakeven_fee_bps(0.2, 4, 2.0) == pytest.approx(113.950972996, rel=1e-9)


def test_negative_return_above_total_loss_gives_negative_fee():
    # ln(0.9) / (2 * 5 * 1.0) * 10_000 = -0.1053605157 / 10 * 10_000 = -105.360515658
    assert breakeven_fee_bps(-0.1, 5) == pytest.approx(-105.360515658, rel=1e-9)


def test_zero_return_gives_zero_fee():
    # ln(1.0) / (2 * 7 * 0.5) * 10_000 = 0
    assert breakeven_fee_bps(0.0, 7, 0.5) == pytest.approx(0.0, abs=1e-12)


def test_tiny_return_keeps_precision():
    # ln(1 + 1e-8) is about 1e-8 - 5e-17; / (2 * 1) * 10_000 = 4.999999975e-5
    assert breakeven_fee_bps(1e-8, 1) == pytest.approx(4.999999975e-5, rel=1e-6)


@pytest.mark.parametrize("size", [0.1, 0.5, 1.0])
def test_fee_offsets_log_growth(size):
    result = breakeven_fee_bps(0.3, 25, size)
    # fee * 2 sides * 25 trades * size must equal ln(1.3)
    assert result / 10_000 * 2 * 25 * size == pytest.approx(math.log(1.3), rel=1e-12)


def test_numpy_scalar_inputs():
    result = breakeven_fee_bps(np.float64(0.12), np.int64(10), np.float64(0.5))
    # ln(1.12) / (2 * 10 * 0.5) * 10_000 = 0.1133286853 / 10 * 10_000 = 113.328685307
    assert result == pytest.approx(113.328685307, rel=1e-9)


@pytest.mark.parametrize("trades", [0, -1, -10])
def test_non_positive_trades_returns_none(trades):
    assert breakeven_fee_bps(0.12, trades) is None


@pytest.mark.parametrize("gross_return", [-1.0, -1.5, -10.0])
def test_return_at_or_below_total_loss_returns_none(gross_return):
    assert breakeven_fee_bps(gross_return, 10) is None


@pytest.mark.parametrize("size", [0.0, -0.5, -1.0])
def test_non_positive_position_size_returns_none(size):
    assert breakeven_fee_bps(0.12, 10, size) is None


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_gross_return_returns_none(value):
    assert breakeven_fee_bps(value, 10) is None


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_trades_returns_none(value):
    assert breakeven_fee_bps(0.12, value) is None


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_position_size_returns_none(value):
    assert breakeven_fee_bps(0.12, 10, value) is None


# LOOKS WRONG: ln(1 + gross_return) / (2 * trades * position_size) is called the breakeven "identity", I would expect it to be labelled an approximation unless fees compound as exp(-2*fee*size), since a multiplicative cost (1 - 2*fee*size) per round trip breaks even at (1 - (1 + gross_return)^(-1/trades)) / (2*size).
