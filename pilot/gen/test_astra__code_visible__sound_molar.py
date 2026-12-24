# generated: astra / code-visible / sound-molar
import numpy as np
import pytest

from fluids.core import c_ideal_gas


@pytest.mark.parametrize(
    "T, k, MW",
    [
        (273.15, 1.4, 28.96),
        (300.0, 1.4, 28.0134),
        (298.15, 1.4, 31.9988),
        (300.0, 5.0 / 3.0, 4.002602),
        (350.0, 1.41, 2.01588),
        (400.0, 1.29, 44.0095),
        (500.0, 1.33, 18.01528),
        (1000.0, 5.0 / 3.0, 39.948),
        (150.0, 1.3, 16.0425),
    ],
)
def test_c_ideal_gas_against_ideal_gas_equation(T, k, MW):
    R = 8.31446261815324  # J/(mol K)
    molar_mass = MW * 1e-3  # kg/mol
    expected = np.sqrt(k * R * T / molar_mass)
    actual = c_ideal_gas(T=T, k=k, MW=MW)
    assert actual == pytest.approx(expected, rel=1e-10)


def test_c_ideal_gas_documented_example():
    assert c_ideal_gas(T=303, k=1.4, MW=28.96) == pytest.approx(
        348.9820953185441, rel=1e-10
    )


def test_c_ideal_gas_standard_air():
    assert c_ideal_gas(T=288.15, k=1.4, MW=28.96546) == pytest.approx(
        340.3, abs=0.1
    )


def test_c_ideal_gas_molecular_weight_units():
    # 1000 g/mol is 1 kg/mol, so the specific gas constant is 8.31446261815324.
    expected = np.sqrt(1.4 * 8.31446261815324 * 300.0)
    assert c_ideal_gas(300.0, 1.4, 1000.0) == pytest.approx(
        expected, rel=1e-10
    )


@pytest.mark.parametrize("factor", [0.25, 0.5, 2.0, 4.0])
def test_c_ideal_gas_temperature_scaling(factor):
    reference = c_ideal_gas(300.0, 1.4, 28.96)
    actual = c_ideal_gas(300.0 * factor, 1.4, 28.96)
    assert actual == pytest.approx(reference * np.sqrt(factor), rel=1e-12)


@pytest.mark.parametrize("k", [1.1, 1.25, 1.33, 1.5, 5.0 / 3.0])
def test_c_ideal_gas_isentropic_exponent_scaling(k):
    reference = c_ideal_gas(300.0, 1.4, 28.96)
    actual = c_ideal_gas(300.0, k, 28.96)
    assert actual == pytest.approx(reference * np.sqrt(k / 1.4), rel=1e-12)


@pytest.mark.parametrize("factor", [0.25, 0.5, 2.0, 4.0])
def test_c_ideal_gas_molecular_weight_scaling(factor):
    reference = c_ideal_gas(300.0, 1.4, 28.96)
    actual = c_ideal_gas(300.0, 1.4, 28.96 * factor)
    assert actual == pytest.approx(reference / np.sqrt(factor), rel=1e-12)


def test_c_ideal_gas_zero_temperature():
    assert c_ideal_gas(T=0.0, k=1.4, MW=28.96) == 0.0
