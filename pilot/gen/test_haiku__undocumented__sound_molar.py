# generated: haiku / undocumented / sound-molar
import numpy as np
import pytest

from fluids.core import c_ideal_gas

# CODATA 2018 universal gas constant, J/(mol K). Hardcoded so the reference
# values do not depend on the library under test.
R_GAS = 8.314462618

# Units: this implementation computes R/MW with R in J/(mol K), so MW must be
# in kg/mol (SI) for the result to be in m/s. If MW is given in g/mol, the
# result is low by a factor of sqrt(1000) (about 31.6). The tests below use
# kg/mol.


def _reference_speed_of_sound(T, k, MW_kg_per_mol):
    return np.sqrt(k * (R_GAS / MW_kg_per_mol) * T)


def test_dry_air_at_20C_matches_known_speed_of_sound():
    # Dry air, MW = 28.964 g/mol, k = 1.4, T = 293.15 K.
    # Accepted value is about 343.2 m/s.
    c = c_ideal_gas(T=293.15, k=1.4, MW=0.028964)
    assert c == pytest.approx(343.24, rel=1e-4)


def test_matches_independent_formula_for_air():
    c = c_ideal_gas(T=293.15, k=1.4, MW=0.028964)
    expected = _reference_speed_of_sound(293.15, 1.4, 0.028964)
    assert c == pytest.approx(float(expected), rel=1e-12)


def test_matches_independent_formula_for_hydrogen():
    c = c_ideal_gas(T=273.15, k=1.41, MW=0.00201588)
    expected = _reference_speed_of_sound(273.15, 1.41, 0.00201588)
    assert c == pytest.approx(float(expected), rel=1e-12)


def test_matches_independent_formula_for_monatomic_helium():
    c = c_ideal_gas(T=300.0, k=5.0 / 3.0, MW=0.0040026)
    expected = _reference_speed_of_sound(300.0, 5.0 / 3.0, 0.0040026)
    assert c == pytest.approx(float(expected), rel=1e-12)


def test_scales_with_square_root_of_temperature():
    c1 = c_ideal_gas(T=250.0, k=1.4, MW=0.028964)
    c4 = c_ideal_gas(T=1000.0, k=1.4, MW=0.028964)
    assert c4 == pytest.approx(2.0 * c1, rel=1e-12)


def test_scales_with_square_root_of_heat_capacity_ratio():
    c1 = c_ideal_gas(T=300.0, k=1.0, MW=0.029)
    c4 = c_ideal_gas(T=300.0, k=4.0, MW=0.029)
    assert c4 == pytest.approx(2.0 * c1, rel=1e-12)


def test_scales_inversely_with_square_root_of_molecular_weight():
    c1 = c_ideal_gas(T=300.0, k=1.4, MW=0.004)
    c4 = c_ideal_gas(T=300.0, k=1.4, MW=0.016)
    assert c1 == pytest.approx(2.0 * c4, rel=1e-12)


def test_increases_monotonically_with_temperature():
    temps = np.linspace(200.0, 1500.0, 30)
    values = [c_ideal_gas(T=float(t), k=1.4, MW=0.028964) for t in temps]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_lighter_gas_is_faster_at_same_conditions():
    c_he = c_ideal_gas(T=300.0, k=5.0 / 3.0, MW=0.0040026)
    c_air = c_ideal_gas(T=300.0, k=1.4, MW=0.028964)
    c_co2 = c_ideal_gas(T=300.0, k=1.289, MW=0.04401)
    assert c_he > c_air > c_co2


def test_returns_positive_finite_float_for_physical_inputs():
    c = c_ideal_gas(T=300.0, k=1.3, MW=0.044)
    assert isinstance(c, float)
    assert np.isfinite(c)
    assert c > 0.0


def test_zero_temperature_gives_zero_speed():
    assert c_ideal_gas(T=0.0, k=1.4, MW=0.028964) == pytest.approx(0.0, abs=1e-12)
