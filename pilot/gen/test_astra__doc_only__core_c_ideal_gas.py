# generated: astra / doc-only / core.c_ideal_gas
import numpy as np
import pytest

from fluids.core import c_ideal_gas


# Universal gas constant [J/(mol*K)] = Avogadro constant * Boltzmann constant.
R = 6.02214076e23 * 1.380649e-23


@pytest.mark.parametrize(
    "T, k, MW, expected",
    [
        (
            303.0, 1.4, 28.96,
            np.sqrt(1.4 * R * 1000.0 * 303.0 / 28.96),  # sqrt(1.4 * R * 1000 * 303 / 28.96)
        ),
        (
            273.15, 1.4, 28.0134,
            np.sqrt(1.4 * R * 1000.0 * 273.15 / 28.0134),  # sqrt(1.4 * R * 1000 * 273.15 / 28.0134)
        ),
        (
            298.15, 5.0 / 3.0, 4.002602,
            np.sqrt((5.0 / 3.0) * R * 1000.0 * 298.15 / 4.002602),  # sqrt((5/3) * R * 1000 * 298.15 / 4.002602)
        ),
        (
            350.0, 1.29, 44.01,
            np.sqrt(1.29 * R * 1000.0 * 350.0 / 44.01),  # sqrt(1.29 * R * 1000 * 350 / 44.01)
        ),
        (
            1000.0, 1.4, 2.016,
            np.sqrt(1.4 * R * 1000.0 * 1000.0 / 2.016),  # sqrt(1.4 * R * 1000 * 1000 / 2.016)
        ),
        (
            150.0, 1.66, 131.293,
            np.sqrt(1.66 * R * 1000.0 * 150.0 / 131.293),  # sqrt(1.66 * R * 1000 * 150 / 131.293)
        ),
    ],
)
def test_c_ideal_gas_equation(T, k, MW, expected):
    # Allow for rounding and historical values of the universal gas constant.
    assert c_ideal_gas(T=T, k=k, MW=MW) == pytest.approx(expected, rel=1e-6)


def test_c_ideal_gas_zero_temperature():
    expected = 0.0  # sqrt(1.4 * R * 1000 * 0 / 28.96) = 0
    assert c_ideal_gas(T=0.0, k=1.4, MW=28.96) == expected


def test_c_ideal_gas_temperature_scaling():
    baseline = c_ideal_gas(T=250.0, k=1.4, MW=28.96)
    expected = 2.0 * baseline  # sqrt(1000 / 250) * baseline = 2 * baseline
    assert c_ideal_gas(T=1000.0, k=1.4, MW=28.96) == pytest.approx(
        expected, rel=1e-12
    )


def test_c_ideal_gas_isentropic_exponent_scaling():
    baseline = c_ideal_gas(T=300.0, k=1.2, MW=28.96)
    expected = np.sqrt(1.6 / 1.2) * baseline  # sqrt(1.6 / 1.2) * baseline
    assert c_ideal_gas(T=300.0, k=1.6, MW=28.96) == pytest.approx(
        expected, rel=1e-12
    )


def test_c_ideal_gas_molecular_weight_scaling():
    baseline = c_ideal_gas(T=300.0, k=1.4, MW=10.0)
    expected = 0.5 * baseline  # sqrt(10 / 40) * baseline = 0.5 * baseline
    assert c_ideal_gas(T=300.0, k=1.4, MW=40.0) == pytest.approx(
        expected, rel=1e-12
    )
