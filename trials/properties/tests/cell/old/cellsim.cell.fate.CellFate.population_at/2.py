import numpy as np
import pytest

from cellsim.cell.fate import CellFate


def make_fate(k, doubling_time_s=None, half_life_s=None, fate="test"):
    return CellFate(
        occupancy=0.5,
        effect=0.5,
        k_net_per_s=k,
        fate=fate,
        doubling_time_s=doubling_time_s,
        half_life_s=half_life_s,
    )


def test_time_zero_returns_initial_population():
    # 250 * exp(1e-5 * 0) = 250 * 1 = 250
    assert make_fate(1e-5).population_at(0.0, N0=250.0) == pytest.approx(250.0)


def test_default_initial_population_is_one():
    # 1 * exp(0.001 * 1000) = e^1 = 2.718281828459045
    assert make_fate(0.001).population_at(1000.0) == pytest.approx(2.718281828459045)


def test_growth_with_positive_rate():
    # 100 * exp(2e-4 * 5000) = 100 * e^1 = 271.8281828459045
    result = make_fate(2e-4).population_at(5000.0, N0=100.0)
    assert result == pytest.approx(271.8281828459045)


def test_decline_with_negative_rate():
    # 1000 * exp(-5e-4 * 4000) = 1000 * e^-2 = 135.3352832366127
    result = make_fate(-5e-4).population_at(4000.0, N0=1000.0)
    assert result == pytest.approx(135.3352832366127)


def test_zero_net_rate_keeps_population_constant():
    # 42 * exp(0 * 86400) = 42
    assert make_fate(0.0).population_at(86400.0, N0=42.0) == pytest.approx(42.0)


def test_population_doubles_after_doubling_time():
    # k = ln2 / 86400, so N(86400) = 10 * exp(ln2) = 20
    fate = make_fate(np.log(2.0) / 86400.0, doubling_time_s=86400.0)
    assert fate.population_at(86400.0, N0=10.0) == pytest.approx(20.0)


def test_population_quadruples_after_two_doubling_times():
    # 10 * 2^2 = 40
    fate = make_fate(np.log(2.0) / 86400.0, doubling_time_s=86400.0)
    assert fate.population_at(172800.0, N0=10.0) == pytest.approx(40.0)


def test_population_halves_after_half_life():
    # k = -ln2 / 3600, so N(3600) = 80 * exp(-ln2) = 40
    fate = make_fate(-np.log(2.0) / 3600.0, half_life_s=3600.0)
    assert fate.population_at(3600.0, N0=80.0) == pytest.approx(40.0)


def test_rate_is_applied_per_second():
    # 1 * exp(1e-5 * 86400) = e^0.864 = 2.3726350...
    expected = np.exp(0.864)
    assert make_fate(1e-5).population_at(86400.0) == pytest.approx(expected)


def test_population_scales_linearly_with_initial_population():
    # N(t; 7) = 7 * N(t; 1)
    fate = make_fate(3e-4)
    one = fate.population_at(2000.0, N0=1.0)
    seven = fate.population_at(2000.0, N0=7.0)
    assert seven == pytest.approx(7.0 * one)


def test_successive_intervals_compose():
    # N(1000 + 2000) from N0=5 equals N(2000) starting from N(1000)
    # = 5 * exp(-2e-4 * 3000) = 5 * e^-0.6
    fate = make_fate(-2e-4)
    middle = fate.population_at(1000.0, N0=5.0)
    final = fate.population_at(2000.0, N0=middle)
    assert final == pytest.approx(5.0 * np.exp(-0.6))
    assert fate.population_at(3000.0, N0=5.0) == pytest.approx(final)
