import math

import numpy as np
import pytest

from cellsim.cell.compartments import (
    CellGeometry,
    Permeability,
    intracellular_concentration,
)


def make_perm(p=1e-6, **kwargs):
    return Permeability(P_cm_per_s=p, **kwargs)


def make_geom(volume=1e-12, area=5e-6, **kwargs):
    return CellGeometry(volume_cm3=volume, membrane_area_cm2=area, **kwargs)


# Base case: tau = V/(P*A) = 1e-12 / (1e-6 * 5e-6) = 1e-12 / 5e-12 = 0.2 s
TAU = 0.2


def test_zero_time_gives_zero():
    # 1 * (1 - exp(0)) = 0
    result = intracellular_concentration(1.0, 0.0, make_perm(), make_geom())
    assert result == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    "t_s, expected",
    [
        (0.1, 0.3934693402873666),  # t/tau = 0.5: 1 - exp(-0.5)
        (0.2, 0.6321205588285577),  # t/tau = 1: 1 - exp(-1)
        (0.4, 0.8646647167633873),  # t/tau = 2: 1 - exp(-2)
        (1.0, 0.9932620530009145),  # t/tau = 5: 1 - exp(-5)
    ],
)
def test_known_time_points(t_s, expected):
    result = intracellular_concentration(1.0, t_s, make_perm(), make_geom())
    assert result == pytest.approx(expected, rel=1e-9)


def test_half_time():
    # t = tau*ln(2) gives 1 - 1/2 = 0.5, so 0.01 M * 0.5 = 0.005 M
    result = intracellular_concentration(
        0.01, TAU * math.log(2.0), make_perm(), make_geom()
    )
    assert result == pytest.approx(0.005, rel=1e-9)


def test_infinite_time_gives_outside_concentration():
    # 0.003 * (1 - exp(-inf)) = 0.003
    result = intracellular_concentration(0.003, math.inf, make_perm(), make_geom())
    assert result == pytest.approx(0.003, rel=1e-12)


def test_very_long_time_approaches_outside_concentration():
    # t/tau = 200/0.2 = 1000; exp(-1000) is negligible, so C_in = 0.5
    result = intracellular_concentration(0.5, 200.0, make_perm(), make_geom())
    assert result == pytest.approx(0.5, rel=1e-12)


def test_early_time_is_nearly_linear():
    # x = t/tau = 2e-7/0.2 = 1e-6; 1 - exp(-x) = x - x^2/2 = 9.999995e-7
    result = intracellular_concentration(1.0, 2e-7, make_perm(), make_geom())
    assert result == pytest.approx(9.999995e-7, rel=1e-6, abs=0.0)


def test_zero_outside_concentration_gives_zero():
    # 0 * (1 - exp(-1)) = 0
    result = intracellular_concentration(0.0, TAU, make_perm(), make_geom())
    assert result == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("c_out", [1e-9, 1e-3, 0.15, 2.0])
def test_proportional_to_outside_concentration(c_out):
    # C_out * (1 - exp(-1)) = C_out * 0.6321205588285577
    result = intracellular_concentration(c_out, TAU, make_perm(), make_geom())
    assert result == pytest.approx(c_out * 0.6321205588285577, rel=1e-9, abs=0.0)


def test_higher_permeability_shortens_tau():
    # tau = 1e-12 / (2e-6 * 5e-6) = 0.1 s; t/tau = 2: 1 - exp(-2)
    result = intracellular_concentration(1.0, 0.2, make_perm(p=2e-6), make_geom())
    assert result == pytest.approx(0.8646647167633873, rel=1e-9)


def test_larger_volume_lengthens_tau():
    # tau = 2e-12 / (1e-6 * 5e-6) = 0.4 s; t/tau = 0.5: 1 - exp(-0.5)
    result = intracellular_concentration(
        1.0, 0.2, make_perm(), make_geom(volume=2e-12)
    )
    assert result == pytest.approx(0.3934693402873666, rel=1e-9)


def test_larger_area_shortens_tau():
    # tau = 1e-12 / (1e-6 * 1e-5) = 0.1 s; t/tau = 2: 1 - exp(-2)
    result = intracellular_concentration(
        1.0, 0.2, make_perm(), make_geom(area=1e-5)
    )
    assert result == pytest.approx(0.8646647167633873, rel=1e-9)


def test_slow_permeant():
    # tau = 4e-9 / (1e-8 * 2e-5) = 4e-9 / 2e-13 = 20000 s
    # t/tau = 10000/20000 = 0.5; 0.1 * (1 - exp(-0.5)) = 0.03934693402873666
    result = intracellular_concentration(
        0.1, 10000.0, make_perm(p=1e-8), make_geom(volume=4e-9, area=2e-5)
    )
    assert result == pytest.approx(0.03934693402873666, rel=1e-9)


def test_provenance_and_labels_do_not_change_value():
    # Both have tau = 0.2 s, so both give 1 - exp(-1) = 0.6321205588285577
    plain = intracellular_concentration(1.0, TAU, make_perm(), make_geom())
    tagged = intracellular_concentration(
        1.0,
        TAU,
        make_perm(source="martini", trust="calibrated", note="example"),
        make_geom(label="other cell"),
    )
    assert plain == pytest.approx(0.6321205588285577, rel=1e-9)
    assert tagged == pytest.approx(0.6321205588285577, rel=1e-9)


def test_monotonic_and_bounded_over_time():
    # From the formula: 0 <= C_in <= C_out, non-decreasing in t
    times = np.linspace(0.0, 2.0, 101)
    values = np.array(
        [
            intracellular_concentration(0.2, float(t), make_perm(), make_geom())
            for t in times
        ]
    )
    # expected: 0.2 * (1 - exp(-t/0.2))
    expected = 0.2 * -np.expm1(-times / TAU)
    np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-15)
    assert np.all(np.diff(values) >= 0.0)
    assert np.all((values >= 0.0) & (values <= 0.2))
