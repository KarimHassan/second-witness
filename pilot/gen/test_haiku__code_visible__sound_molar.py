# generated: haiku / code-visible / sound-molar
# NOTE: The reference value below is the one given in the function's own docstring example
# (c_ideal_gas(T=303, k=1.4, MW=28.96) == 348.98...). The implementation as written computes
# R/MW, but the docstring defines R_specific = R*1000/MW (MW in g/mol -> kg/mol). Without the
# factor of 1000, the implementation returns about 11.04 m/s for this input, so the tests that
# check the physical value are expected to FAIL against the current code.

import math

import numpy as np
import pytest

from fluids.core import c_ideal_gas

R_UNIVERSAL = 8.314462618  # J/(mol K), CODATA 2018


def _reference_speed_of_sound(T, k, MW):
    """Independent reference: c = sqrt(k * R_specific * T), R_specific = R * 1000 / MW [J/(kg K)]."""
    R_specific = R_UNIVERSAL * 1000.0 / MW
    return math.sqrt(k * R_specific * T)


def test_matches_docstring_example():
    assert c_ideal_gas(T=303, k=1.4, MW=28.96) == pytest.approx(348.9820953185441, rel=1e-6)


@pytest.mark.parametrize(
    "T, k, MW",
    [
        (303.0, 1.4, 28.96),   # air
        (273.15, 1.4, 2.016),  # hydrogen
        (293.15, 1.3, 44.01),  # CO2-like
        (500.0, 1.67, 4.0026), # helium-like monatomic
        (1000.0, 1.1, 18.02),  # steam-like
    ],
)
def test_matches_independent_reference(T, k, MW):
    expected = _reference_speed_of_sound(T, k, MW)
    assert c_ideal_gas(T=T, k=k, MW=MW) == pytest.approx(expected, rel=1e-6)


def test_air_at_standard_temperature_is_in_expected_range():
    # Dry air near 288 K has a sound speed of roughly 340 m/s.
    c = c_ideal_gas(T=288.15, k=1.4, MW=28.96)
    assert 335.0 < c < 345.0


def test_scales_with_square_root_of_temperature():
    c1 = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    c4 = c_ideal_gas(T=1200.0, k=1.4, MW=28.96)
    assert c4 == pytest.approx(2.0 * c1, rel=1e-9)


def test_scales_with_square_root_of_isentropic_exponent():
    c1 = c_ideal_gas(T=300.0, k=1.0, MW=28.96)
    c4 = c_ideal_gas(T=300.0, k=4.0, MW=28.96)
    assert c4 == pytest.approx(2.0 * c1, rel=1e-9)


def test_scales_inversely_with_square_root_of_molecular_weight():
    c1 = c_ideal_gas(T=300.0, k=1.4, MW=4.0)
    c4 = c_ideal_gas(T=300.0, k=1.4, MW=16.0)
    assert c4 == pytest.approx(c1 / 2.0, rel=1e-9)


def test_lighter_gas_has_higher_sound_speed():
    c_heavy = c_ideal_gas(T=300.0, k=1.4, MW=44.0)
    c_light = c_ideal_gas(T=300.0, k=1.4, MW=2.0)
    assert c_light > c_heavy


def test_increases_monotonically_with_temperature():
    temps = np.linspace(200.0, 1000.0, 20)
    speeds = np.array([c_ideal_gas(T=float(t), k=1.4, MW=28.96) for t in temps])
    assert np.all(np.diff(speeds) > 0.0)


def test_zero_temperature_gives_zero_speed():
    assert c_ideal_gas(T=0.0, k=1.4, MW=28.96) == pytest.approx(0.0, abs=1e-12)


def test_returns_positive_finite_float_for_physical_inputs():
    c = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    assert isinstance(c, float)
    assert math.isfinite(c)
    assert c > 0.0
