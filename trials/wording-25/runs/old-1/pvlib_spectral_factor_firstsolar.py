import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_firstsolar

# Arbitrary user coefficients c1..c6
C = [0.9, -0.01, 0.02, 0.03, -0.04, 0.005]

MODULE_TYPES = ["cdte", "monosi", "xsi", "multisi", "polysi", "cigs", "asi"]


def approx(value):
    return pytest.approx(value, rel=0, abs=1e-8)


@pytest.mark.parametrize("index, expected", [
    (0, 1.0),          # 1
    (1, 4.0),          # AMa = 4
    (2, 2.25),         # Pw = 2.25
    (3, 2.0),          # sqrt(4) = 2
    (4, 1.5),          # sqrt(2.25) = 1.5
    (5, 2.6666666667), # 4 / sqrt(2.25) = 4 / 1.5
])
def test_each_coefficient_multiplies_its_documented_term(index, expected):
    coefficients = [0.0] * 6
    coefficients[index] = 1.0
    result = spectral_factor_firstsolar(2.25, 4.0, coefficients=coefficients)
    assert result == approx(expected)


@pytest.mark.parametrize("pw, am, expected", [
    # 0.9 - 0.01 + 0.02 + 0.03 - 0.04 + 0.005 = 0.905
    (1.0, 1.0, 0.905),
    # 0.9 - 0.04 + 0.045 + 0.06 - 0.06 + 0.005*4/1.5 = 0.9183333333
    (2.25, 4.0, 0.9183333333),
    # 0.9 - 0.0225 + 0.08 + 0.045 - 0.08 + 0.005*2.25/2 = 0.928125
    (4.0, 2.25, 0.928125),
])
def test_full_equation(pw, am, expected):
    result = spectral_factor_firstsolar(pw, am, coefficients=C)
    assert result == approx(expected)


def test_array_inputs_are_evaluated_elementwise():
    pw = np.array([1.0, 2.25, 4.0])
    am = np.array([1.0, 4.0, 2.25])
    result = spectral_factor_firstsolar(pw, am, coefficients=C)
    # same arithmetic as in test_full_equation
    np.testing.assert_allclose(
        result, [0.905, 0.9183333333, 0.928125], rtol=0, atol=1e-8)


def test_low_precipitable_water_is_raised_to_default_minimum():
    result = spectral_factor_firstsolar(0.01, 1.0, coefficients=C)
    # Pw -> 0.1, sqrt(0.1) = 0.316227766
    # 0.9 - 0.01 + 0.002 + 0.03 - 0.04*0.316227766 + 0.005/0.316227766
    # = 0.925162278
    assert result == approx(0.925162278)


def test_high_precipitable_water_is_nan():
    # 8.5 > default maximum of 8
    result = spectral_factor_firstsolar(8.5, 1.5, coefficients=C)
    assert np.isnan(result)


def test_high_precipitable_water_only_affects_its_own_element():
    result = spectral_factor_firstsolar(
        np.array([1.0, 8.5]), np.array([1.0, 1.0]), coefficients=C)
    assert result[0] == approx(0.905)  # sum of C
    assert np.isnan(result[1])


def test_low_airmass_is_raised_to_default_minimum():
    result = spectral_factor_firstsolar(1.0, 0.3, coefficients=C)
    # AMa -> 0.58, sqrt(0.58) = 0.761577311
    # 0.9 - 0.0058 + 0.02 + 0.03*0.761577311 - 0.04 + 0.005*0.58
    # = 0.899947319
    assert result == approx(0.899947319)


def test_high_airmass_is_lowered_to_default_maximum():
    result = spectral_factor_firstsolar(1.0, 15.0, coefficients=C)
    # AMa -> 10, sqrt(10) = 3.16227766
    # 0.9 - 0.1 + 0.02 + 0.03*3.16227766 - 0.04 + 0.05 = 0.92486833
    assert result == approx(0.92486833)


def test_custom_min_precipitable_water():
    result = spectral_factor_firstsolar(
        0.5, 1.0, coefficients=C, min_precipitable_water=1.0)
    # Pw -> 1, AMa = 1: sum of C = 0.905
    assert result == approx(0.905)


def test_custom_max_precipitable_water():
    result = spectral_factor_firstsolar(
        4.0, 1.0, coefficients=C, max_precipitable_water=3.0)
    assert np.isnan(result)


@pytest.mark.parametrize("am, limits", [
    (1.0, {"min_airmass_absolute": 2.25}),
    (5.0, {"max_airmass_absolute": 2.25}),
])
def test_custom_airmass_limits(am, limits):
    result = spectral_factor_firstsolar(4.0, am, coefficients=C, **limits)
    # AMa -> 2.25, Pw = 4: 0.928125, as in test_full_equation
    assert result == approx(0.928125)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_default_coefficients_follow_documented_form(module_type):
    am, pw = np.meshgrid([1.0, 2.0, 3.0, 5.0], [0.5, 1.0, 2.5, 5.0])
    am, pw = am.ravel(), pw.ravel()
    result = spectral_factor_firstsolar(pw, am, module_type=module_type)
    basis = np.column_stack(
        [np.ones_like(am), am, pw, np.sqrt(am), np.sqrt(pw), am / np.sqrt(pw)])
    fitted = np.linalg.lstsq(basis, result, rcond=None)[0]
    # 16 points and 6 unknowns: residuals vanish only if Eq. 1 holds
    np.testing.assert_allclose(basis @ fitted, result, rtol=0, atol=1e-8)


@pytest.mark.parametrize("first, second", [
    ("monosi", "xsi"),
    ("multisi", "polysi"),
])
def test_module_type_aliases(first, second):
    a = spectral_factor_firstsolar(2.0, 3.0, module_type=first)
    b = spectral_factor_firstsolar(2.0, 3.0, module_type=second)
    assert a == approx(b)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_is_case_insensitive(module_type):
    lower = spectral_factor_firstsolar(2.0, 3.0, module_type=module_type)
    upper = spectral_factor_firstsolar(
        2.0, 3.0, module_type=module_type.upper())
    assert upper == approx(lower)


# LOOKS WRONG: `max_airmass_absolute` is described as "minimum absolute airmass", expected "maximum absolute airmass", since larger values are lowered to it.
# LOOKS WRONG: the accepted `module_type` values are listed as 'cdte', 'monosi', 'xsi', 'multisi', 'polysi', expected 'cigs' and 'asi' too, since the bullets below offer them.
# LOOKS WRONG: the multi-Si module is called "anonymous" and also identified as "Manufacturer 2 Model C" from [3], expected one or the other, since the two statements conflict.

# NOT SETTLED: passing both `module_type` and `coefficients` could be an error or one could take precedence; which should happen?
