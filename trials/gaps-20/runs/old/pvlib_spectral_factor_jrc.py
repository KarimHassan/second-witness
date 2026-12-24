import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_jrc

COEFFS = (0.1, 0.02, 0.005)  # arbitrary (a1, a2, a3), chosen to be distinguishable
MODULE_TYPES = ["cdte", "multisi"]


@pytest.mark.parametrize(
    "airmass, kc, expected",
    [
        # 1 + 0 + 0 + 0
        (1.5, 1.0, 1.0),
        # 1 + 0.1*(0.6065306597 - 0.3678794412) + 0.02*(-0.5) + 0
        # = 1 + 0.0238651219 - 0.01
        (1.5, 0.5, 1.0138651218541191),
        # 1 + 0.1*(1 - 0.3678794412) + 0.02*(-1) + 0.005*1.5
        # = 1 + 0.0632120559 - 0.02 + 0.0075
        (3.0, 0.0, 1.0507120558828558),
        # 1 + 0.1*(0.3011942119 - 0.3678794412) + 0.02*0.2 + 0.005*(-0.5)
        # = 1 - 0.0066685229 + 0.004 - 0.0025
        (1.0, 1.2, 0.994831477074076),
        # 1 + 0.1*(0.4493289641 - 0.3678794412) + 0.02*(-0.2) + 0.005*3.5
        # = 1 + 0.0081449523 - 0.004 + 0.0175
        (5.0, 0.8, 1.021644952294578),
    ],
)
def test_custom_coefficients_scalar(airmass, kc, expected):
    result = spectral_factor_jrc(airmass, kc, coefficients=COEFFS)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "coefficients, expected",
    [
        # 1 + 1*(0.6065306597 - 0.3678794412)
        ((1.0, 0.0, 0.0), 1.2386512185411911),
        # 1 + 1*(0.5 - 1)
        ((0.0, 1.0, 0.0), 0.5),
        # 1 + 1*(2.5 - 1.5)
        ((0.0, 0.0, 1.0), 2.0),
        # all terms vanish
        ((0.0, 0.0, 0.0), 1.0),
    ],
)
def test_each_coefficient_multiplies_its_own_term(coefficients, expected):
    result = spectral_factor_jrc(2.5, 0.5, coefficients=coefficients)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("container", [tuple, list, np.array])
def test_coefficients_accept_array_like(container):
    result = spectral_factor_jrc(1.5, 0.5, coefficients=container(COEFFS))
    # 1 + 0.1*0.2386512185 + 0.02*(-0.5)
    assert result == pytest.approx(1.0138651218541191, rel=1e-12)


def test_array_inputs_are_elementwise():
    airmass = np.array([1.5, 1.5, 3.0, 1.0])
    kc = np.array([1.0, 0.5, 0.0, 1.2])
    # same arithmetic as in test_custom_coefficients_scalar
    expected = np.array(
        [1.0, 1.0138651218541191, 1.0507120558828558, 0.994831477074076]
    )
    result = spectral_factor_jrc(airmass, kc, coefficients=COEFFS)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_scalar_and_array_broadcast():
    result = spectral_factor_jrc(
        np.array([1.5, 2.5]), 1.0, coefficients=COEFFS
    )
    # 1 + 0.005*0 ; 1 + 0.005*1
    np.testing.assert_allclose(result, [1.0, 1.005], rtol=1e-12)


def test_nan_inputs_propagate():
    result = spectral_factor_jrc(
        np.array([np.nan, 1.5]), np.array([1.0, np.nan]), coefficients=COEFFS
    )
    assert np.all(np.isnan(result))


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_unity_at_reference_conditions(module_type):
    # kc = 1 and AM = 1.5 make all three terms zero for any a_n
    result = spectral_factor_jrc(1.5, 1.0, module_type=module_type)
    assert result == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_follows_documented_equation(module_type):
    def m(am, kc):
        return spectral_factor_jrc(am, kc, module_type=module_type)

    # At kc = 1, AM = 2.5: M - 1 = a3*1
    a3 = m(2.5, 1.0) - 1
    # At AM = 1.5: M - 1 = a1*(exp(-kc) - exp(-1)) + a2*(kc - 1)
    matrix = np.array(
        [
            [1 - np.exp(-1), -1.0],
            [np.exp(-0.5) - np.exp(-1), -0.5],
        ]
    )
    rhs = np.array([m(1.5, 0.0) - 1, m(1.5, 0.5) - 1])
    a1, a2 = np.linalg.solve(matrix, rhs)

    airmass = np.array([1.0, 2.0, 4.0, 6.0])
    kc = np.array([0.2, 0.7, 0.9, 1.1])
    expected = (
        1
        + a1 * (np.exp(-kc) - np.exp(-1))
        + a2 * (kc - 1)
        + a3 * (airmass - 1.5)
    )
    np.testing.assert_allclose(m(airmass, kc), expected, rtol=1e-10)


def test_module_types_use_different_coefficients():
    airmass = np.array([3.0, 1.5])
    kc = np.array([1.0, 0.3])
    cdte = spectral_factor_jrc(airmass, kc, module_type="cdte")
    multisi = spectral_factor_jrc(airmass, kc, module_type="multisi")
    assert not np.allclose(cdte, multisi, rtol=0, atol=1e-8)

# NOT SETTLED: The a1, a2, a3 values for 'cdte' and 'multisi' are not given, so their absolute outputs are untested; what are they, and which Huld et al. k_n and I_sc0* values produce them?
# NOT SETTLED: It is not stated what happens when both module_type and coefficients are passed; should the coefficients override the module type, or should this raise an error?
# NOT SETTLED: No valid range is given for clearsky_index, and values above 1 occur with cloud enhancement; should the equation extrapolate (as I would expect from its form), or should kc be clipped?
# NOT SETTLED: No airmass limit is given, although the linear a3 term grows without bound near the horizon; should large airmass be extrapolated, clipped or returned as NaN?
# NOT SETTLED: "Relative airmass" does not say whether pressure correction is excluded, and the source's airmass model is unstated (ESRA applies an altitude correction); which airmass were the coefficients fitted with?
