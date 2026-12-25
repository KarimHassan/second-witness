import numpy as np
import pytest

from cellsim.cell.fate import CellFate


def make(k_net_per_s, occupancy=0.5, effect=0.5, fate="test"):
    # Only k_net_per_s enters N(t) = N0*exp(k_net*t). The other fields are placeholders.
    return CellFate(
        occupancy=occupancy,
        effect=effect,
        k_net_per_s=k_net_per_s,
        fate=fate,
        doubling_time_s=None,
        half_life_s=None,
    )


def test_one_doubling():
    cell = make(np.log(2) / 3600.0)
    # 1 * exp((ln2/3600) * 3600) = exp(ln2) = 2
    assert cell.population_at(3600.0) == pytest.approx(2.0, rel=1e-12)


def test_three_doublings_with_N0():
    cell = make(np.log(2) / 3600.0)
    # 100 * exp(3*ln2) = 100 * 8 = 800
    assert cell.population_at(10800.0, N0=100.0) == pytest.approx(800.0, rel=1e-12)


def test_one_half_life():
    cell = make(-np.log(2) / 7200.0)
    # 1000 * exp(-ln2) = 500
    assert cell.population_at(7200.0, N0=1000.0) == pytest.approx(500.0, rel=1e-12)


def test_two_half_lives_default_N0():
    cell = make(-np.log(2) / 7200.0)
    # 1 * exp(-2*ln2) = 0.25
    assert cell.population_at(14400.0) == pytest.approx(0.25, rel=1e-12)


def test_general_growth_value():
    cell = make(2e-5)
    # 50 * exp(2e-5 * 86400) = 50 * exp(1.728)
    assert cell.population_at(86400.0, N0=50.0) == pytest.approx(
        50.0 * np.exp(1.728), rel=1e-12
    )


def test_general_decay_value():
    cell = make(-3e-5)
    # 200 * exp(-3e-5 * 100000) = 200 * exp(-3)
    assert cell.population_at(100000.0, N0=200.0) == pytest.approx(
        200.0 * np.exp(-3.0), rel=1e-12
    )


def test_time_zero_returns_N0():
    cell = make(1e-4)
    # 37 * exp(1e-4 * 0) = 37
    assert cell.population_at(0.0, N0=37.0) == pytest.approx(37.0, rel=1e-12)


def test_zero_net_rate_keeps_population_constant():
    cell = make(0.0)
    # 42 * exp(0 * 1e6) = 42
    assert cell.population_at(1e6, N0=42.0) == pytest.approx(42.0, rel=1e-12)


def test_default_N0_is_one():
    cell = make(1e-5)
    # 1 * exp(1e-5 * 1e5) = e
    assert cell.population_at(1e5) == pytest.approx(np.e, rel=1e-12)


def test_linear_in_N0():
    cell = make(1e-5)
    # N(t; 7) = 7 * N(t; 1) = 7 * exp(1e-5 * 5e4) = 7 * exp(0.5)
    assert cell.population_at(5e4, N0=7.0) == pytest.approx(
        7.0 * np.exp(0.5), rel=1e-12
    )


def test_successive_intervals_compose():
    cell = make(-1.5e-5)
    # exp(k*(t1+t2)) = exp(k*t1) * exp(k*t2)
    halfway = cell.population_at(20000.0, N0=10.0)
    # 10 * exp(-1.5e-5 * 50000) = 10 * exp(-0.75)
    assert cell.population_at(30000.0, N0=halfway) == pytest.approx(
        10.0 * np.exp(-0.75), rel=1e-12
    )


def test_depends_on_k_net_not_occupancy_effect_or_fate():
    a = make(1e-5, occupancy=0.1, effect=0.2, fate="a")
    b = make(1e-5, occupancy=0.9, effect=0.8, fate="b")
    # both: 3 * exp(1e-5 * 2e5) = 3 * exp(2)
    expected = 3.0 * np.exp(2.0)
    assert a.population_at(2e5, N0=3.0) == pytest.approx(expected, rel=1e-12)
    assert b.population_at(2e5, N0=3.0) == pytest.approx(expected, rel=1e-12)
