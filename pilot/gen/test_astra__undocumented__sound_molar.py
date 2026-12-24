# generated: astra / undocumented / sound-molar
import numpy as np
import pytest

from fluids.core import c_ideal_gas


# Universal gas constant in J/(mol*K), from the exact SI constants.
R = 1.380649e-23 * 6.02214076e23


@pytest.mark.parametrize(
    "T, k, MW",
    [
        (273.15, 1.4, 0.02896546),  # Dry air
        (300.0, 5.0 / 3.0, 0.004002602),  # Helium
        (298.15, 1.4, 0.00201588),  # Hydrogen
        (350.0, 1.3, 0.0440095),  # Carbon dioxide
        (500.0, 5.0 / 3.0, 0.039948),  # Argon
        (1000.0, 1.25, 0.01801528),  # Water vapor
    ],
)
def test_c_ideal_gas_from_pressure_and_density(T, k, MW):
    pressure = 101325.0
    density = pressure * MW / (R * T)
    expected = np.sqrt(k * pressure / density)
    assert c_ideal_gas(T, k, MW) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "T, k, MW, expected",
    [
        (273.15, 1.4, 0.02896546, 331.3),
        (293.15, 1.4, 0.02896546, 343.2),
        (300.0, 5.0 / 3.0, 0.004002602, 1019.1),
    ],
)
def test_c_ideal_gas_reference_speeds(T, k, MW, expected):
    assert c_ideal_gas(T, k, MW) == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("factor", [0.25, 0.5, 2.0, 4.0, 10.0])
def test_c_ideal_gas_temperature_scaling(factor):
    baseline = c_ideal_gas(300.0, 1.4, 0.028)
    actual = c_ideal_gas(300.0 * factor, 1.4, 0.028)
    assert actual == pytest.approx(baseline * np.sqrt(factor), rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 0.5, 2.0, 4.0, 10.0])
def test_c_ideal_gas_molar_mass_scaling(factor):
    baseline = c_ideal_gas(300.0, 1.4, 0.028)
    actual = c_ideal_gas(300.0, 1.4, 0.028 * factor)
    assert actual == pytest.approx(baseline / np.sqrt(factor), rel=1e-12)


@pytest.mark.parametrize("k", [1.01, 1.1, 1.3, 1.4, 5.0 / 3.0])
def test_c_ideal_gas_heat_capacity_ratio_scaling(k):
    baseline = c_ideal_gas(300.0, 1.2, 0.028)
    actual = c_ideal_gas(300.0, k, 0.028)
    assert actual == pytest.approx(baseline * np.sqrt(k / 1.2), rel=1e-12)


def test_c_ideal_gas_zero_temperature():
    assert c_ideal_gas(0.0, 1.4, 0.02896546) == 0.0
