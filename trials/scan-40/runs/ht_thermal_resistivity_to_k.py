import numpy as np
import pytest

from ht.conduction import thermal_resistivity_to_k


def test_documented_example():
    # k = 1/r = 1/4 = 0.25 W/m/K
    assert thermal_resistivity_to_k(4) == pytest.approx(0.25, rel=1e-12)


def test_unit_resistivity():
    # k = 1/1 = 1 W/m/K
    assert thermal_resistivity_to_k(1.0) == pytest.approx(1.0, rel=1e-12)


def test_resistivity_below_one():
    # k = 1/0.0025 = 400 W/m/K
    assert thermal_resistivity_to_k(0.0025) == pytest.approx(400.0, rel=1e-12)


def test_resistivity_above_one():
    # k = 1/40 = 0.025 W/m/K
    assert thermal_resistivity_to_k(40.0) == pytest.approx(0.025, rel=1e-12)


def test_non_terminating_reciprocal():
    # k = 1/3 = 0.333333333333... W/m/K
    assert thermal_resistivity_to_k(3.0) == pytest.approx(0.3333333333333333, rel=1e-12)


def test_integer_input_uses_true_division():
    # k = 1/8 = 0.125 W/m/K, not the floor-division result 0
    assert thermal_resistivity_to_k(8) == pytest.approx(0.125, rel=1e-12)


def test_very_small_resistivity():
    # k = 1/1e-8 = 1e8 W/m/K
    assert thermal_resistivity_to_k(1e-8) == pytest.approx(1e8, rel=1e-12)


def test_very_large_resistivity():
    # k = 1/1e8 = 1e-8 W/m/K
    assert thermal_resistivity_to_k(1e8) == pytest.approx(1e-8, rel=1e-12, abs=0.0)


def test_numpy_scalar_input():
    # k = 1/np.float64(2.5) = 0.4 W/m/K
    assert thermal_resistivity_to_k(np.float64(2.5)) == pytest.approx(0.4, rel=1e-12)


def test_product_of_k_and_r_is_one():
    # k = 1/r, so k*r = 1 for every positive r
    for r in np.logspace(-6, 6, 25):
        assert thermal_resistivity_to_k(float(r)) * r == pytest.approx(1.0, rel=1e-12)


def test_applying_twice_recovers_input():
    # 1/(1/7.3) = 7.3
    k = thermal_resistivity_to_k(7.3)
    assert thermal_resistivity_to_k(k) == pytest.approx(7.3, rel=1e-12)


# NOT SETTLED: The documentation does not say what r = 0 (an idealised perfect conductor) gives; should it return infinity or raise an error such as ZeroDivisionError?
