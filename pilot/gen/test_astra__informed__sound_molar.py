# generated: astra / informed / sound-molar
import numpy as np
import pytest

from fluids.core import c_ideal_gas


@pytest.mark.parametrize(
    "T, k, MW, expected",
    [
        (303.0, 1.4, 28.96, np.sqrt(1.4 * 8.31446261815324 * 303.0 / 0.02896)),  # sqrt(1.4 * R * 303 / (28.96 / 1000))
        (273.15, 1.4, 28.0134, np.sqrt(1.4 * 8.31446261815324 * 273.15 / 0.0280134)),  # sqrt(1.4 * R * 273.15 / (28.0134 / 1000))
        (300.0, 5.0 / 3.0, 4.002602, np.sqrt((5.0 / 3.0) * 8.31446261815324 * 300.0 / 0.004002602)),  # sqrt((5/3) * R * 300 / (4.002602 / 1000))
        (400.0, 1.3, 44.01, np.sqrt(1.3 * 8.31446261815324 * 400.0 / 0.04401)),  # sqrt(1.3 * R * 400 / (44.01 / 1000))
        (1000.0, 1.4, 2.016, np.sqrt(1.4 * 8.31446261815324 * 1000.0 / 0.002016)),  # sqrt(1.4 * R * 1000 / (2.016 / 1000))
    ],
)
def test_c_ideal_gas_documented_equation(T, k, MW, expected):
    assert c_ideal_gas(T=T, k=k, MW=MW) == pytest.approx(expected, rel=1e-7)


def test_c_ideal_gas_molecular_weight_unit_conversion():
    # R = 8.31446261815324 J/(mol K), MW = 20 g/mol = 0.020 kg/mol
    expected = np.sqrt(166289.2523630648)  # sqrt(1.25 * 8.31446261815324 * 320 / 0.020)
    assert c_ideal_gas(T=320.0, k=1.25, MW=20.0) == pytest.approx(expected, rel=1e-7)


def test_c_ideal_gas_zero_temperature():
    expected = 0.0  # sqrt(1.4 * 8.31446261815324 * 0 / 0.02896)
    assert c_ideal_gas(T=0.0, k=1.4, MW=28.96) == expected
