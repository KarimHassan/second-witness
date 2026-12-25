import numpy as np
import pytest

from cellsim.cell.fate import CellFate


def make_fate(k, fate="test", doubling=None, half=None):
    return CellFate(
        occupancy=0.5,
        effect=0.5,
        k_net_per_s=k,
        fate=fate,
        doubling_time_s=doubling,
        half_life_s=half,
    )


def test_time_zero_returns_initial_population():
    # 250 * exp(1e-5 * 0) = 250 * 1 = 250
    assert make_fate(1e-5).population_at(0.0, N0=250.0) == pytest.approx(250.0, rel=1e-12)


def test_default_initial_population_is_one():
    # 1 * exp(0.001 * 1000) = e^1 = 2.718281828459045
    assert make_fate(0.001).population_at(1000.0) == pytest.approx(2.718281828459045, rel=1e-12)


def test_growth_over_one_doubling_time():
    # k = ln2 / 86400; 100 * exp(k * 86400) = 100 * 2 = 200
    T = 86400.0
    cell = make_fate(np.log(2.0) / T, doubling=T)
    assert cell.population_at(T, N0=100.0) == pytest.approx(200.0, rel=1e-12)


def test_growth_over_three_doubling_times():
    # 10 * 2^3 = 80
    T = 3600.0
    cell = make_fate(np.log(2.0) / T, doubling=T)
    assert cell.population_at(3 * T, N0=10.0) == pytest.approx(80.0, rel=1e-12)


def test_decline_over_one_half_life():
    # k = -ln2 / 7200; 1000 * exp(-ln2) = 500
    T = 7200.0
    cell = make_fate(-np.log(2.0) / T, half=T)
    assert cell.population_at(T, N0=1000.0) == pytest.approx(500.0, rel=1e-12)


def test_decline_over_two_half_lives():
    # 1000 * (1/2)^2 = 250
    T = 7200.0
    cell = make_fate(-np.log(2.0) / T, half=T)
    assert cell.population_at(2 * T, N0=1000.0) == pytest.approx(250.0, rel=1e-12)


def test_zero_net_rate_keeps_population_constant():
    # 42 * exp(0 * 1e6) = 42
    assert make_fate(0.0).population_at(1e6, N0=42.0) == pytest.approx(42.0, rel=1e-12)


def test_fractional_time_general_value():
    # k*t = -2e-4 * 2500 = -0.5; 8 * exp(-0.5) = 8 * 0.6065306597126334 = 4.852245277701067
    assert make_fate(-2e-4).population_at(2500.0, N0=8.0) == pytest.approx(4.852245277701067, rel=1e-12)


def test_population_scales_linearly_with_initial_population():
    # k*t = 1e-4 * 5000 = 0.5; 1e6 * exp(0.5) = 1e6 * 1.6487212707001282 = 1648721.2707001282
    cell = make_fate(1e-4)
    assert cell.population_at(5000.0, N0=1e6) == pytest.approx(1648721.2707001282, rel=1e-12)


def test_successive_intervals_compose():
    # exp(k*(t1+t2)) = exp(k*t1) * exp(k*t2); 5 * exp(3e-5 * 30000) = 5 * e^0.9 = 12.29801555578475
    cell = make_fate(3e-5)
    middle = cell.population_at(10000.0, N0=5.0)
    assert cell.population_at(20000.0, N0=middle) == pytest.approx(12.29801555578475, rel=1e-12)
