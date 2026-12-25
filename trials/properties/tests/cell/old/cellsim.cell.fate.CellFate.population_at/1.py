import math

import numpy as np
import pytest

from cellsim.cell.fate import CellFate


def make_fate(k, fate="proliferating", doubling=None, half=None):
    return CellFate(
        occupancy=0.5,
        effect=0.5,
        k_net_per_s=k,
        fate=fate,
        doubling_time_s=doubling,
        half_life_s=half,
    )


def test_time_zero_returns_initial_population():
    cell = make_fate(1e-5)
    # 250 * exp(1e-5 * 0) = 250 * 1 = 250
    assert cell.population_at(0.0, N0=250.0) == pytest.approx(250.0)


def test_default_initial_population_is_one():
    cell = make_fate(0.001)
    # 1 * exp(0.001 * 1000) = e^1 = 2.718281828459045
    assert cell.population_at(1000.0) == pytest.approx(2.718281828459045)


def test_positive_rate_grows_exponentially():
    cell = make_fate(2e-4)
    # 100 * exp(2e-4 * 10000) = 100 * e^2 = 738.905609893065
    assert cell.population_at(10000.0, N0=100.0) == pytest.approx(738.905609893065)


def test_negative_rate_decays_exponentially():
    cell = make_fate(-2e-4, fate="dying")
    # 100 * exp(-2e-4 * 10000) = 100 * e^-2 = 13.53352832366127
    assert cell.population_at(10000.0, N0=100.0) == pytest.approx(13.53352832366127)


def test_zero_rate_keeps_population_constant():
    cell = make_fate(0.0, fate="static")
    # 42 * exp(0 * 1e6) = 42
    assert cell.population_at(1e6, N0=42.0) == pytest.approx(42.0)


def test_population_doubles_after_ln2_over_k():
    k = 1e-5
    t_double = math.log(2.0) / k
    cell = make_fate(k, doubling=t_double)
    # 10 * exp(k * ln2 / k) = 10 * 2 = 20
    assert cell.population_at(t_double, N0=10.0) == pytest.approx(20.0)


def test_population_halves_after_ln2_over_abs_k():
    k = -3e-5
    t_half = math.log(2.0) / 3e-5
    cell = make_fate(k, fate="dying", half=t_half)
    # 10 * exp(-3e-5 * ln2 / 3e-5) = 10 * 0.5 = 5
    assert cell.population_at(t_half, N0=10.0) == pytest.approx(5.0)


@pytest.mark.parametrize("N0", [1.0, 7.5, 1e9])
def test_result_is_proportional_to_initial_population(N0):
    cell = make_fate(5e-4)
    # N0 * exp(5e-4 * 2000) = N0 * e^1
    assert cell.population_at(2000.0, N0=N0) == pytest.approx(N0 * math.e)


@pytest.mark.parametrize("k", [4e-5, -4e-5])
def test_successive_intervals_compose(k):
    cell = make_fate(k)
    # N(t1 + t2) from N0 equals N(t2) starting from N(t1)
    middle = cell.population_at(3600.0, N0=50.0)
    chained = cell.population_at(7200.0, N0=middle)
    # 50 * exp(k * (3600 + 7200)) = 50 * exp(k * 10800)
    expected = 50.0 * np.exp(k * 10800.0)
    assert chained == pytest.approx(expected)
    assert cell.population_at(10800.0, N0=50.0) == pytest.approx(expected)


def test_one_day_of_exposure_uses_seconds():
    cell = make_fate(1e-5)
    # 1000 * exp(1e-5 * 86400) = 1000 * exp(0.864)
    assert cell.population_at(86400.0, N0=1000.0) == pytest.approx(1000.0 * math.exp(0.864))
