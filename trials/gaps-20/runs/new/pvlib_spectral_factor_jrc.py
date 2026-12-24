import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_jrc

COEFFS = (0.1, 0.02, -0.01)
MODULE_TYPES = ["cdte", "multisi"]


@pytest.mark.parametrize(
    "airmass, kc, expected",
    [
        # 1 + 0.1*(0.6065306597 - 0.3678794412) + 0.02*(-0.5) - 0.01*0
        # = 1 + 0.0238651219 - 0.01
        (1.5, 0.5, 1.0138651218541191),
        # 1 + 0.1*(0.4493289641 - 0.3678794412) + 0.02*(-0.2) - 0.01*1.5
        # = 1 + 0.0081449523 - 0.004 - 0.015
        (3.0, 0.8, 0.9891449522945779),
        # 1 + 0.1*(0.3011942119 - 0.3678794412) + 0.02*0.2 - 0.01*(-0.5)
        # = 1 - 0.0066685229 + 0.004 + 0.005
        (1.0, 1.2, 1.002331477074076),
        # 1 + 0.1*(1 - 0.3678794412) + 0.02*(-1) - 0.01*0
        # = 1 + 0.0632120559 - 0.02
        (1.5, 0.0, 1.0432120558828558),
    ],
)
def test_custom_coefficients_match_equation(airmass, kc, expected):
    result = spectral_factor_jrc(airmass, kc, coefficients=COEFFS)
    assert result == pytest.approx(expected, rel=1e-12)


def test_first_coefficient_multiplies_exponential_term():
    # 1 + 1*(exp(-0.5) - exp(-1)) = 1 + 0.6065306597 - 0.3678794412
    result = spectral_factor_jrc(4.0, 0.5, coefficients=(1.0, 0.0, 0.0))
    assert result == pytest.approx(1.2386512185411911, rel=1e-12)


def test_second_coefficient_multiplies_clearsky_index_term():
    # 1 + 1*(0.25 - 1) = 0.25
    result = spectral_factor_jrc(4.0, 0.25, coefficients=(0.0, 1.0, 0.0))
    assert result == pytest.approx(0.25, rel=1e-12)


def test_third_coefficient_multiplies_airmass_term():
    # 1 + 0.1*(4.0 - 1.5) = 1.25
    result = spectral_factor_jrc(4.0, 0.25, coefficients=(0.0, 0.0, 0.1))
    assert result == pytest.approx(1.25, rel=1e-12)


@pytest.mark.parametrize("container", [tuple, list, np.array])
def test_coefficients_accept_array_like(container):
    # 1 + 0.0238651219 - 0.01 - 0.01*0 = 1.0138651219
    result = spectral_factor_jrc(1.5, 0.5, coefficients=container(COEFFS))
    assert result == pytest.approx(1.0138651218541191, rel=1e-12)


def test_array_inputs_are_elementwise():
    airmass = np.array([1.5, 3.0, 1.0])
    kc = np.array([0.5, 0.8, 1.2])
    # same arithmetic as the first three parametrized cases
    expected = np.array([1.0138651218541191,
                         0.9891449522945779,
                         1.002331477074076])
    result = spectral_factor_jrc(airmass, kc, coefficients=COEFFS)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_scalar_and_array_inputs_broadcast():
    # AM=1.5: 1.0138651219
    # AM=3.5: 1.0138651219 - 0.01*2 = 0.9938651219
    result = spectral_factor_jrc(np.array([1.5, 3.5]), 0.5,
                                 coefficients=COEFFS)
    np.testing.assert_allclose(
        result, [1.0138651218541191, 0.9938651218541191], rtol=1e-12)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_is_unity_at_reference_conditions(module_type):
    # 1 + a1*(e^-1 - e^-1) + a2*(1 - 1) + a3*(1.5 - 1.5) = 1
    result = spectral_factor_jrc(1.5, 1.0, module_type=module_type)
    assert result == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_follows_documented_functional_form(module_type):
    def f(am, kc):
        return spectral_factor_jrc(am, kc, module_type=module_type)

    # At kc=1: M - 1 = a3*(AM - 1.5), so AM=2.5 gives a3
    a3 = f(2.5, 1.0) - 1
    # At AM=1.5: M - 1 = a1*(e^-kc - e^-1) + a2*(kc - 1)
    # kc=0:   a1*(1 - e^-1) - a2
    # kc=0.5: a1*(e^-0.5 - e^-1) - 0.5*a2
    matrix = np.array([[1 - np.exp(-1), -1.0],
                       [np.exp(-0.5) - np.exp(-1), -0.5]])
    rhs = np.array([f(1.5, 0.0) - 1, f(1.5, 0.5) - 1])
    a1, a2 = np.linalg.solve(matrix, rhs)

    # independent point predicted from the equation
    expected = (1 + a1*(np.exp(-0.8) - np.exp(-1)) + a2*(0.8 - 1)
                + a3*(3.0 - 1.5))
    assert f(3.0, 0.8) == pytest.approx(expected, abs=1e-10)

# NOT SETTLED: passing both module_type and coefficients could mean that coefficients override the preset or that the call is rejected; which is intended?
