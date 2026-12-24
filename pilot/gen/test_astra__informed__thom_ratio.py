# generated: astra / informed / thom-ratio
import numpy as np
import pytest

from fluids.two_phase_voidage import Thom


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug, expected",
    [
        # alpha = 1 / (1 + (0.6/0.4) * (2.5/800)^0.89 * (1e-3/1e-5)^0.18)
        (0.4, 800.0, 2.5, 1e-3, 1e-5, 1.0 / (1.0 + 1.5 * (1.0 / 320.0)**0.89 * 100.0**0.18)),
        # alpha = 1 / (1 + 1 * (1/1000)^0.89 * 100^0.18) = 1 / (1 + 10^-2.31)
        (0.5, 1000.0, 1.0, 1e-3, 1e-5, 1.0 / (1.0 + 10.0**-2.31)),
        # alpha = 1 / (1 + 3 * (1/100)^0.89 * 10^0.18) = 1 / (1 + 3 * 10^-1.60)
        (0.25, 900.0, 9.0, 2e-4, 2e-5, 1.0 / (1.0 + 3.0 * 10.0**-1.60)),
        # alpha = 1 / (1 + 9 * (1/10)^0.89 * 1000^0.18) = 1 / (1 + 9 * 10^-0.35)
        (0.1, 700.0, 70.0, 1e-2, 1e-5, 1.0 / (1.0 + 9.0 * 10.0**-0.35)),
        # alpha = 1 / (1 + 1 * 1^0.89 * 100^0.18) = 1 / (1 + 10^0.36)
        (0.5, 100.0, 100.0, 1e-3, 1e-5, 1.0 / (1.0 + 10.0**0.36)),
        # alpha = 1 / (1 + 1 * 1^0.89 * (1/100)^0.18) = 1 / (1 + 10^-0.36)
        (0.5, 100.0, 100.0, 1e-5, 1e-3, 1.0 / (1.0 + 10.0**-0.36)),
        # alpha = 1 / (1 + 4 * (1/100)^0.89 * 1^0.18) = 1 / (1 + 4 * 10^-1.78)
        (0.2, 1000.0, 10.0, 1e-4, 1e-4, 1.0 / (1.0 + 4.0 * 10.0**-1.78)),
        # alpha = 1 / (1 + 9999 * (1/1000)^0.89 * 100^0.18) = 1 / (1 + 9999 * 10^-2.31)
        (0.0001, 1000.0, 1.0, 1e-3, 1e-5, 1.0 / (1.0 + 9999.0 * 10.0**-2.31)),
        # alpha = 1 / (1 + (1/999) * (1/10)^0.89 * 10^0.18) = 1 / (1 + 10^-0.71 / 999)
        (0.999, 800.0, 80.0, 1e-4, 1e-5, 1.0 / (1.0 + 10.0**-0.71 / 999.0)),
    ],
)
def test_thom_documented_equation(x, rhol, rhog, mul, mug, expected):
    actual = Thom(x, rhol, rhog, mul, mug)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("x", [0.001, 0.1, 0.25, 0.5, 0.75, 0.999])
def test_thom_equal_phase_properties(x):
    expected = x  # alpha = 1 / (1 + ((1-x)/x) * 1^0.89 * 1^0.18) = x
    actual = Thom(x, 500.0, 500.0, 1e-4, 1e-4)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)


def test_thom_pure_gas():
    expected = 1.0  # alpha = 1 / (1 + ((1-1)/1) * (2.5/800)^0.89 * 100^0.18) = 1
    assert Thom(1.0, 800.0, 2.5, 1e-3, 1e-5) == expected


def test_thom_increasing_liquid_viscosity_decreases_void_fraction():
    low = Thom(0.5, 1000.0, 10.0, 1e-4, 1e-5)
    high = Thom(0.5, 1000.0, 10.0, 1e-3, 1e-5)
    # (1/alpha_high - 1) / (1/alpha_low - 1) = (1e-3/1e-4)^0.18 = 10^0.18
    expected_ratio = 10.0**0.18
    assert 0.0 < high < low < 1.0
    actual_ratio = (1.0 / high - 1.0) / (1.0 / low - 1.0)
    np.testing.assert_allclose(actual_ratio, expected_ratio, rtol=1e-13, atol=0.0)


def test_thom_increasing_gas_viscosity_increases_void_fraction():
    low = Thom(0.5, 1000.0, 10.0, 1e-3, 1e-5)
    high = Thom(0.5, 1000.0, 10.0, 1e-3, 1e-4)
    # (1/alpha_high - 1) / (1/alpha_low - 1) = (1e-5/1e-4)^0.18 = 10^-0.18
    expected_ratio = 10.0**-0.18
    assert 0.0 < low < high < 1.0
    actual_ratio = (1.0 / high - 1.0) / (1.0 / low - 1.0)
    np.testing.assert_allclose(actual_ratio, expected_ratio, rtol=1e-13, atol=0.0)
