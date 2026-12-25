import math

import numpy as np
import pytest

from cellsim.cell.fate import CellFate


def make_fate(k_net_per_s):
    """Build a CellFate whose doubling time or half-life agrees with k_net."""
    doubling = math.log(2) / k_net_per_s if k_net_per_s > 0 else None
    half = math.log(2) / -k_net_per_s if k_net_per_s < 0 else None
    if k_net_per_s > 0:
        fate = "proliferation"
    elif k_net_per_s < 0:
        fate = "death"
    else:
        fate = "stasis"
    return CellFate(
        occupancy=0.5,
        effect=0.5,
        k_net_per_s=k_net_per_s,
        fate=fate,
        doubling_time_s=doubling,
        half_life_s=half,
    )


def test_growth_with_default_N0():
    # N = 1 * exp(1e-3 * 1000) = exp(1) = 2.718281828459045
    assert make_fate(1e-3).population_at(1000.0) == pytest.approx(2.718281828459045, rel=1e-12)


def test_decline_with_default_N0():
    # N = 1 * exp(-1e-3 * 1000) = exp(-1) = 0.36787944117144233
    assert make_fate(-1e-3).population_at(1000.0) == pytest.approx(0.36787944117144233, rel=1e-12)


def test_growth_with_explicit_N0():
    # N = 500 * exp(2e-5 * 36000) = 500 * exp(0.72) = 500 * 2.054433210643888 = 1027.216605321944
    assert make_fate(2e-5).population_at(36000.0, N0=500.0) == pytest.approx(1027.216605321944, rel=1e-12)


def test_decline_with_explicit_N0():
    # N = 1e6 * exp(-4e-5 * 50000) = 1e6 * exp(-2) = 135335.2832366127
    assert make_fate(-4e-5).population_at(50000.0, N0=1e6) == pytest.approx(135335.2832366127, rel=1e-12)


def test_N0_passed_positionally():
    # N = 10 * exp(5e-4 * 1000) = 10 * exp(0.5) = 16.487212707001282
    assert make_fate(5e-4).population_at(1000.0, 10.0) == pytest.approx(16.487212707001282, rel=1e-12)


def test_one_doubling_time_doubles_population():
    # k = ln2 / 86400; N = 100 * exp(ln2) = 100 * 2 = 200
    k = math.log(2) / 86400.0
    assert make_fate(k).population_at(86400.0, N0=100.0) == pytest.approx(200.0, rel=1e-12)


def test_three_doubling_times():
    # k = ln2 / 86400; t = 3 * 86400 = 259200; N = 100 * 2**3 = 800
    k = math.log(2) / 86400.0
    assert make_fate(k).population_at(259200.0, N0=100.0) == pytest.approx(800.0, rel=1e-12)


def test_one_half_life_halves_population():
    # k = -ln2 / 3600; N = 100 * exp(-ln2) = 100 / 2 = 50
    k = -math.log(2) / 3600.0
    assert make_fate(k).population_at(3600.0, N0=100.0) == pytest.approx(50.0, rel=1e-12)


def test_zero_time_returns_N0():
    # N = 42 * exp(k * 0) = 42 * 1 = 42
    assert make_fate(1e-3).population_at(0.0, N0=42.0) == pytest.approx(42.0, rel=1e-12)


def test_zero_net_rate_keeps_population_constant():
    # N = 250 * exp(0 * 1e6) = 250
    assert make_fate(0.0).population_at(1e6, N0=250.0) == pytest.approx(250.0, rel=1e-12)


def test_successive_intervals_compose():
    # N(1000 + 2000) = N(2000) started from N(1000), since exp(a) * exp(b) = exp(a + b)
    cell = make_fate(3e-4)
    first = cell.population_at(1000.0, N0=7.0)
    second = cell.population_at(2000.0, N0=first)
    # 7 * exp(3e-4 * 3000) = 7 * exp(0.9)
    assert second == pytest.approx(7.0 * np.exp(0.9), rel=1e-12)
    assert cell.population_at(3000.0, N0=7.0) == pytest.approx(second, rel=1e-12)


def test_time_series_is_log_linear():
    # ln(N(t) / N0) = k * t = -1e-4 * t
    cell = make_fate(-1e-4)
    times = np.array([0.0, 100.0, 1000.0, 10000.0])
    values = np.array([cell.population_at(float(t), N0=20.0) for t in times])
    np.testing.assert_allclose(np.log(values / 20.0), -1e-4 * times, rtol=1e-10, atol=1e-12)
