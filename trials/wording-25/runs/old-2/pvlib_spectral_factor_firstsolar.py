import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_firstsolar


# Arbitrary user coefficients c1..c6, chosen to make hand arithmetic easy
COEFFS = (1.0, 0.01, 0.02, 0.03, 0.04, 0.05)
MODULE_TYPES = ['cdte', 'monosi', 'xsi', 'multisi', 'polysi', 'cigs', 'asi']


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize('index, expected', [
    (0, 1.0),    # c1 term: 1
    (1, 2.25),   # c2 term: AMa = 2.25
    (2, 1.44),   # c3 term: Pw = 1.44
    (3, 1.5),    # c4 term: sqrt(2.25) = 1.5
    (4, 1.2),    # c5 term: sqrt(1.44) = 1.2
    (5, 1.875),  # c6 term: AMa / sqrt(Pw) = 2.25 / 1.2 = 1.875
])
def test_each_term_of_equation(index, expected):
    coefficients = [0.0] * 6
    coefficients[index] = 1.0
    result = spectral_factor_firstsolar(1.44, 2.25, coefficients=coefficients)
    check(result, expected)


def test_full_equation_first_point():
    # 1 + 0.01*4 + 0.02*4 + 0.03*2 + 0.04*2 + 0.05*4/2
    # = 1 + 0.04 + 0.08 + 0.06 + 0.08 + 0.10 = 1.36
    result = spectral_factor_firstsolar(4.0, 4.0, coefficients=COEFFS)
    check(result, 1.36)


def test_full_equation_second_point():
    # 1 + 0.01*2.25 + 0.02*0.25 + 0.03*1.5 + 0.04*0.5 + 0.05*2.25/0.5
    # = 1 + 0.0225 + 0.005 + 0.045 + 0.02 + 0.225 = 1.3175
    result = spectral_factor_firstsolar(0.25, 2.25, coefficients=COEFFS)
    check(result, 1.3175)


def test_array_inputs_are_elementwise():
    pw = np.array([4.0, 0.25])
    am = np.array([4.0, 2.25])
    result = spectral_factor_firstsolar(pw, am, coefficients=COEFFS)
    # values derived in the two full-equation tests above
    check(result, [1.36, 1.3175])


def test_low_precipitable_water_is_raised_to_default_minimum():
    # Pw 0.05 -> 0.1, sqrt(0.1) = 0.316227766017
    # 1 + 0.04 + 0.02*0.1 + 0.06 + 0.04*0.316227766017 + 0.05*4/0.316227766017
    # = 1 + 0.04 + 0.002 + 0.06 + 0.012649110641 + 0.632455532034
    # = 1.747104642675
    result = spectral_factor_firstsolar(0.05, 4.0, coefficients=COEFFS)
    check(result, 1.747104642675)


def test_high_precipitable_water_gives_nan():
    # Pw = 9 > default maximum of 8
    result = spectral_factor_firstsolar(9.0, 2.0, coefficients=COEFFS)
    assert np.all(np.isnan(result))


def test_high_precipitable_water_nan_only_for_affected_element():
    result = spectral_factor_firstsolar(
        np.array([4.0, 9.0]), np.array([4.0, 4.0]), coefficients=COEFFS)
    # first element is 1.36 (see full-equation test), second is out of range
    check(result[0], 1.36)
    assert np.isnan(result[1])


def test_low_airmass_is_raised_to_default_minimum():
    # AMa 0.2 -> 0.58, sqrt(0.58) = 0.761577310586
    # 1 + 0.01*0.58 + 0.08 + 0.03*0.761577310586 + 0.08 + 0.05*0.58/2
    # = 1 + 0.0058 + 0.08 + 0.022847319318 + 0.08 + 0.0145
    # = 1.203147319318
    result = spectral_factor_firstsolar(4.0, 0.2, coefficients=COEFFS)
    check(result, 1.203147319318)


def test_high_airmass_is_lowered_to_default_maximum():
    # AMa 12 -> 10, sqrt(10) = 3.162277660168
    # 1 + 0.1 + 0.08 + 0.03*3.162277660168 + 0.08 + 0.05*10/2
    # = 1 + 0.1 + 0.08 + 0.094868329805 + 0.08 + 0.25
    # = 1.604868329805
    result = spectral_factor_firstsolar(4.0, 12.0, coefficients=COEFFS)
    check(result, 1.604868329805)


def test_custom_min_precipitable_water():
    # Pw 0.5 -> 1; c3 term only gives Pw = 1
    result = spectral_factor_firstsolar(
        0.5, 2.0, coefficients=(0, 0, 1, 0, 0, 0), min_precipitable_water=1.0)
    check(result, 1.0)


def test_custom_max_precipitable_water():
    # Pw = 4 > 3 -> nan
    result = spectral_factor_firstsolar(
        4.0, 2.0, coefficients=COEFFS, max_precipitable_water=3.0)
    assert np.all(np.isnan(result))


def test_custom_min_airmass():
    # AMa 1 -> 1.5; c2 term only gives AMa = 1.5
    result = spectral_factor_firstsolar(
        2.0, 1.0, coefficients=(0, 1, 0, 0, 0, 0), min_airmass_absolute=1.5)
    check(result, 1.5)


def test_custom_max_airmass():
    # AMa 5 -> 3; c2 term only gives AMa = 3
    result = spectral_factor_firstsolar(
        2.0, 5.0, coefficients=(0, 1, 0, 0, 0, 0), max_airmass_absolute=3.0)
    check(result, 3.0)


@pytest.mark.parametrize('module_type', MODULE_TYPES)
def test_module_type_is_case_insensitive(module_type):
    lower = spectral_factor_firstsolar(2.0, 2.0, module_type=module_type)
    upper = spectral_factor_firstsolar(
        2.0, 2.0, module_type=module_type.upper())
    check(upper, lower)


@pytest.mark.parametrize('first, second', [
    ('monosi', 'xsi'),
    ('multisi', 'polysi'),
])
def test_module_type_aliases(first, second):
    pw = np.array([0.5, 1.42, 4.0])
    am = np.array([1.0, 1.5, 5.0])
    check(spectral_factor_firstsolar(pw, am, module_type=first),
          spectral_factor_firstsolar(pw, am, module_type=second))


@pytest.mark.parametrize('module_type', MODULE_TYPES)
def test_modifier_is_near_unity_at_g173_conditions(module_type):
    # M is relative to the ASTM G173 spectrum (AMa = 1.5, Pw about 1.42 cm),
    # so M should be about 1 there, within regression error
    result = spectral_factor_firstsolar(1.42, 1.5, module_type=module_type)
    np.testing.assert_allclose(result, 1.0, atol=0.03)


# LOOKS WRONG: `max_airmass_absolute` is described as "minimum absolute airmass"; it should say "maximum", since larger values are set to this limit.
# LOOKS WRONG: `module_type` lists only 'cdte', 'monosi', 'xsi', 'multisi' and 'polysi' as values, but the list below it also offers 'cigs' and 'asi', so all seven should be named.

# NOT SETTLED: supplying both `module_type` and `coefficients` has no documented result; should one take precedence (which one), or should the call be rejected?
