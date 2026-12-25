import numpy as np
import pytest

from cellsim.cell.fate import CellFate


def make_fate(k_net_per_s):
    """Build a CellFate whose descriptive fields agree with the sign of k_net."""
    if k_net_per_s > 0:
        fate = "proliferation"
        doubling = float(np.log(2) / k_net_per_s)
        half = None
    elif k_net_per_s < 0:
        fate = "death"
        doubling = None
        half = float(np.log(2) / -k_net_per_s)
    else:
        fate = "stasis"
        doubling = None
        half = None
    return CellFate(
        occupancy=0.5,
        effect=0.5,
        k_net_per_s=k_net_per_s,
        fate=fate,
        doubling_time_s=doubling,
        half_life_s=half,
    )


def test_growth_one_e_fold():
    # k*t = 1e-5 * 1e5 = 1, N = 1 * e^1 = 2.718281828459045
    result = make_fate(1e-5).population_at(1e5)
    assert result == pytest.approx(2.718281828459045, rel=1e-12)


def test_decay_with_initial_population():
    # k*t = -2e-5 * 1e5 = -2, N = 1000 * e^-2 = 135.3352832366127
    result = make_fate(-2e-5).population_at(1e5, N0=1000.0)
    assert result == pytest.approx(135.3352832366127, rel=1e-12)


def test_fractional_exponent():
    # k*t = 1e-4 * 3600 = 0.36, N = 200 * e^0.36 = 200 * 1.4333294145603401 = 286.66588291206802
    result = make_fate(1e-4).population_at(3600.0, N0=200.0)
    assert result == pytest.approx(286.66588291206802, rel=1e-12)


def test_default_initial_population_is_one():
    # k*t = -5e-6 * 1e5 = -0.5, N = 1 * e^-0.5 = 0.6065306597126334
    result = make_fate(-5e-6).population_at(1e5)
    assert result == pytest.approx(0.6065306597126334, rel=1e-12)


def test_population_doubles_after_one_doubling_time():
    # k = ln2 / 86400, t = 86400, k*t = ln2, N = 50 * 2 = 100
    k = float(np.log(2) / 86400.0)
    assert make_fate(k).population_at(86400.0, N0=50.0) == pytest.approx(100.0, rel=1e-12)


def test_population_after_three_doubling_times():
    # k = ln2 / 3600, t = 10800, k*t = 3*ln2, N = 10 * 2^3 = 80
    k = float(np.log(2) / 3600.0)
    assert make_fate(k).population_at(10800.0, N0=10.0) == pytest.approx(80.0, rel=1e-12)


def test_population_halves_after_one_half_life():
    # k = -ln2 / 7200, t = 7200, k*t = -ln2, N = 400 / 2 = 200
    k = float(-np.log(2) / 7200.0)
    assert make_fate(k).population_at(7200.0, N0=400.0) == pytest.approx(200.0, rel=1e-12)


def test_time_zero_returns_initial_population():
    # k*0 = 0, N = 123 * e^0 = 123
    assert make_fate(3e-5).population_at(0.0, N0=123.0) == pytest.approx(123.0, rel=1e-12)


def test_zero_net_rate_keeps_population_constant():
    # k = 0, N = 75 * e^0 = 75
    assert make_fate(0.0).population_at(1e6, N0=75.0) == pytest.approx(75.0, rel=1e-12)


def test_scales_linearly_with_initial_population():
    # N(t; 7*N0) = 7 * N(t; N0), since N0 multiplies the exponential
    cell = make_fate(2e-5)
    assert cell.population_at(5e4, N0=7.0) == pytest.approx(
        7.0 * cell.population_at(5e4, N0=1.0), rel=1e-12
    )


def test_successive_intervals_compose():
    # N0*exp(k*(t1+t2)) = (N0*exp(k*t1))*exp(k*t2)
    cell = make_fate(-1e-5)
    after_first = cell.population_at(3e4, N0=500.0)
    assert cell.population_at(4e4, N0=after_first) == pytest.approx(
        cell.population_at(7e4, N0=500.0), rel=1e-12
    )
