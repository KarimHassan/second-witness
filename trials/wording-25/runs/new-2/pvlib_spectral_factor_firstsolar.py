import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_firstsolar


# Distinct values so that swapped or misapplied terms change the result.
COEFFS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

# The documentation does not list the default coefficient values, so the
# module_type tests check only documented behavior and do not pin them.
MODULE_TYPES = ["cdte", "monosi", "xsi", "multisi", "polysi", "cigs", "asi"]


def test_full_equation():
    result = spectral_factor_firstsolar(4.0, 2.25, coefficients=COEFFS)
    # 1 + 2*2.25 + 3*4 + 4*sqrt(2.25) + 5*sqrt(4) + 6*2.25/sqrt(4)
    # = 1 + 4.5 + 12 + 6 + 10 + 6.75 = 40.25
    assert result == pytest.approx(40.25)


@pytest.mark.parametrize("index, expected", [
    (0, 1.0),    # constant: 1
    (1, 2.25),   # AMa: 2.25
    (2, 4.0),    # Pw: 4
    (3, 1.5),    # sqrt(AMa): sqrt(2.25) = 1.5
    (4, 2.0),    # sqrt(Pw): sqrt(4) = 2
    (5, 1.125),  # AMa/sqrt(Pw): 2.25/2 = 1.125
])
def test_each_term(index, expected):
    coefficients = np.zeros(6)
    coefficients[index] = 1.0
    result = spectral_factor_firstsolar(4.0, 2.25, coefficients=coefficients)
    assert result == pytest.approx(expected)


def test_array_inputs_are_elementwise():
    pw = np.array([1.0, 4.0])
    am = np.array([4.0, 2.25])
    result = spectral_factor_firstsolar(pw, am, coefficients=COEFFS)
    # first: 1 + 2*4 + 3*1 + 4*2 + 5*1 + 6*4/1 = 1+8+3+8+5+24 = 49
    # second: 40.25, as in test_full_equation
    np.testing.assert_allclose(result, [49.0, 40.25])


def test_low_precipitable_water_is_raised_to_default_minimum():
    result = spectral_factor_firstsolar(0.02, 2.25, coefficients=COEFFS)
    # Pw -> 0.1
    # 1 + 2*2.25 + 3*0.1 + 4*1.5 + 5*sqrt(0.1) + 6*2.25/sqrt(0.1)
    expected = (1 + 4.5 + 0.3 + 6 + 5 * np.sqrt(0.1)
                + 13.5 / np.sqrt(0.1))
    assert result == pytest.approx(expected)


def test_high_precipitable_water_is_nan():
    result = spectral_factor_firstsolar(
        np.array([4.0, 9.0]), np.array([2.25, 2.25]), coefficients=COEFFS)
    # first: 40.25; second: 9 > 8, so NaN
    np.testing.assert_allclose(result, [40.25, np.nan])


def test_low_airmass_is_raised_to_default_minimum():
    result = spectral_factor_firstsolar(4.0, 0.3, coefficients=COEFFS)
    # AMa -> 0.58
    # 1 + 2*0.58 + 3*4 + 4*sqrt(0.58) + 5*2 + 6*0.58/2
    # = 25.9 + 4*sqrt(0.58)
    assert result == pytest.approx(25.9 + 4 * np.sqrt(0.58))


def test_high_airmass_is_lowered_to_default_maximum():
    result = spectral_factor_firstsolar(4.0, 15.0, coefficients=COEFFS)
    # AMa -> 10
    # 1 + 2*10 + 3*4 + 4*sqrt(10) + 5*2 + 6*10/2 = 73 + 4*sqrt(10)
    assert result == pytest.approx(73 + 4 * np.sqrt(10))


def test_custom_min_precipitable_water():
    result = spectral_factor_firstsolar(
        0.5, 2.25, coefficients=COEFFS, min_precipitable_water=1.0)
    # Pw -> 1
    # 1 + 4.5 + 3 + 6 + 5 + 6*2.25 = 33
    assert result == pytest.approx(33.0)


def test_custom_max_precipitable_water():
    result = spectral_factor_firstsolar(
        4.0, 2.25, coefficients=COEFFS, max_precipitable_water=3.0)
    # 4 > 3, so NaN
    assert np.isnan(result)


def test_custom_min_airmass():
    result = spectral_factor_firstsolar(
        4.0, 1.0, coefficients=COEFFS, min_airmass_absolute=2.25)
    # AMa -> 2.25, giving 40.25 as in test_full_equation
    assert result == pytest.approx(40.25)


def test_custom_max_airmass():
    result = spectral_factor_firstsolar(
        4.0, 5.0, coefficients=COEFFS, max_airmass_absolute=2.25)
    # AMa -> 2.25, giving 40.25 as in test_full_equation
    assert result == pytest.approx(40.25)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_is_case_insensitive(module_type):
    lower = spectral_factor_firstsolar(2.0, 2.0, module_type=module_type)
    upper = spectral_factor_firstsolar(
        2.0, 2.0, module_type=module_type.upper())
    assert upper == pytest.approx(lower)


@pytest.mark.parametrize("first, second", [
    ("monosi", "xsi"),
    ("multisi", "polysi"),
])
def test_module_type_aliases(first, second):
    pw = np.array([0.5, 2.0, 5.0])
    am = np.array([1.0, 2.0, 5.0])
    np.testing.assert_allclose(
        spectral_factor_firstsolar(pw, am, module_type=first),
        spectral_factor_firstsolar(pw, am, module_type=second))


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_default_coefficients_near_unity_at_reference_conditions(module_type):
    # Mismatch is relative to the G173 spectrum (AMa = 1.5, Pw = 1.42 cm),
    # so M should be close to 1 there, allowing for regression error.
    result = spectral_factor_firstsolar(1.42, 1.5, module_type=module_type)
    assert result == pytest.approx(1.0, abs=0.05)


# LOOKS WRONG: max_airmass_absolute is described as the "minimum absolute airmass", expected "maximum", since larger values are set to it.
# LOOKS WRONG: module_type values are listed as 'cdte', 'monosi', 'xsi', 'multisi' and 'polysi', expected 'cigs' and 'asi' too, since the bullets below offer them.
# LOOKS WRONG: default limits (Pw 0.1 to 8 cm, AMa 0.58 to 10) extend well beyond the fitted data (Pw 0.5 to 5 cm, AMa 1 to 5), so results there are unvalidated extrapolations.

# NOT SETTLED: passing both module_type and coefficients could raise or let one take precedence; which is intended?

# WORDING: "short circuit current :math:`M`  is estimated" repeats the symbol and lacks a period, and should read "short circuit current. :math:`M` is estimated".
# WORDING: "spectrums are simulated" should be "spectra are simulated".
