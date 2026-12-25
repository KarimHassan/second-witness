import math

import numpy as np
import pytest

from cellsim.cell.compartments import (
    CellGeometry,
    Permeability,
    intracellular_concentration,
)


def make_inputs():
    # tau = V/(P*A) = 1e-12 / (1e-4 * 1e-8) = 1 s
    perm = Permeability(P_cm_per_s=1e-4)
    geom = CellGeometry(volume_cm3=1e-12, membrane_area_cm2=1e-8)
    return perm, geom


def test_zero_time_gives_zero():
    perm, geom = make_inputs()
    # 2.0 * (1 - exp(0)) = 0
    assert intracellular_concentration(2.0, 0.0, perm, geom) == pytest.approx(0.0, abs=1e-15)


def test_one_time_constant():
    perm, geom = make_inputs()
    # 2.0 * (1 - exp(-1)) = 2.0 * 0.6321205588285577 = 1.2642411176571153
    result = intracellular_concentration(2.0, 1.0, perm, geom)
    assert result == pytest.approx(1.2642411176571153, rel=1e-12)


def test_two_time_constants():
    perm, geom = make_inputs()
    # 1.0 * (1 - exp(-2)) = 0.8646647167633873
    result = intracellular_concentration(1.0, 2.0, perm, geom)
    assert result == pytest.approx(0.8646647167633873, rel=1e-12)


def test_half_time():
    perm, geom = make_inputs()
    # t = tau*ln(2), so 0.01 * (1 - 1/2) = 0.005
    result = intracellular_concentration(0.01, math.log(2.0), perm, geom)
    assert result == pytest.approx(0.005, rel=1e-12)


def test_tau_uses_volume_over_permeability_times_area():
    perm = Permeability(P_cm_per_s=5e-7)
    geom = CellGeometry(volume_cm3=2e-12, membrane_area_cm2=8e-6)
    # tau = 2e-12 / (5e-7 * 8e-6) = 2e-12 / 4e-12 = 0.5 s; t/tau = 1.5/0.5 = 3
    # 4.0 * (1 - exp(-3)) = 4.0 * 0.950212931632136 = 3.800851726528544
    result = intracellular_concentration(4.0, 1.5, perm, geom)
    assert result == pytest.approx(3.800851726528544, rel=1e-12)


def test_very_short_time():
    perm, geom = make_inputs()
    # x = t/tau = 1e-9; 1 - exp(-x) = x - x^2/2 = 9.999999995e-10
    result = intracellular_concentration(1.0, 1e-9, perm, geom)
    assert result == pytest.approx(9.999999995e-10, rel=1e-6, abs=0.0)


def test_infinite_time_gives_outside_concentration():
    perm, geom = make_inputs()
    # exp(-inf) = 0, so C_in = C_out = 0.25
    result = intracellular_concentration(0.25, math.inf, perm, geom)
    assert result == pytest.approx(0.25, rel=1e-12)


def test_long_time_approaches_outside_concentration():
    perm, geom = make_inputs()
    # t/tau = 100; exp(-100) = 3.7e-44, so C_in = 3.0
    result = intracellular_concentration(3.0, 100.0, perm, geom)
    assert result == pytest.approx(3.0, rel=1e-12)


def test_zero_outside_concentration():
    perm, geom = make_inputs()
    # 0 * (1 - exp(-1)) = 0
    assert intracellular_concentration(0.0, 1.0, perm, geom) == pytest.approx(0.0, abs=1e-15)


def test_monotonic_and_bounded_in_time():
    perm, geom = make_inputs()
    times = np.linspace(0.0, 10.0, 51)
    values = np.array([intracellular_concentration(1.5, float(t), perm, geom) for t in times])
    # 1 - exp(-t) rises strictly from 0 and stays below 1, so values stay below 1.5
    assert np.all(np.diff(values) > 0)
    assert np.all(values >= 0.0)
    assert np.all(values < 1.5)


def test_provenance_does_not_change_value():
    _, geom = make_inputs()
    perm = Permeability(P_cm_per_s=1e-4, source="martini", trust="calibrated", note="x")
    # tau = 1 s; 1.0 * (1 - exp(-1)) = 0.6321205588285577
    result = intracellular_concentration(1.0, 1.0, perm, geom)
    assert result == pytest.approx(0.6321205588285577, rel=1e-12)
