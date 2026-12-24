import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_firstsolar


# Arbitrary user coefficients c1..c6, used to check the documented equation:
# M = c1 + c2*AM + c3*Pw + c4*AM**0.5 + c5*Pw**0.5 + c6*AM/Pw**0.5
COEFFS = (0.9, -0.02, 0.03, 0.1, -0.05, 0.004)

MODULE_TYPES = ["cdte", "monosi", "xsi", "multisi", "polysi", "cigs", "asi"]


def expected_m(pw, am, c=COEFFS):
    return (c[0] + c[1] * am + c[2] * pw + c[3] * np.sqrt(am)
            + c[4] * np.sqrt(pw) + c[5] * am / np.sqrt(pw))


@pytest.mark.parametrize("index, expected", [
    (0, 1.0),  # constant term: 1
    (1, 9.0),  # AM = 9
    (2, 4.0),  # Pw = 4
    (3, 3.0),  # sqrt(AM) = sqrt(9) = 3
    (4, 2.0),  # sqrt(Pw) = sqrt(4) = 2
    (5, 4.5),  # AM / sqrt(Pw) = 9 / 2 = 4.5
])
def test_each_coefficient_multiplies_its_documented_term(index, expected):
    coefficients = [0.0] * 6
    coefficients[index] = 1.0
    result = spectral_factor_firstsolar(4.0, 9.0, coefficients=coefficients)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_full_equation_scalar():
    # Pw = 0.25, AM = 4, sqrt(Pw) = 0.5, sqrt(AM) = 2
    # 0.9 - 0.02*4 + 0.03*0.25 + 0.1*2 - 0.05*0.5 + 0.004*4/0.5
    # = 0.9 - 0.08 + 0.0075 + 0.2 - 0.025 + 0.032 = 1.0345
    result = spectral_factor_firstsolar(0.25, 4.0, coefficients=COEFFS)
    np.testing.assert_allclose(result, 1.0345, rtol=1e-12)


def test_full_equation_array():
    pw = np.array([0.25, 4.0])
    am = np.array([4.0, 9.0])
    # first: 1.0345 (see scalar test)
    # second: 0.9 - 0.02*9 + 0.03*4 + 0.1*3 - 0.05*2 + 0.004*9/2
    # = 0.9 - 0.18 + 0.12 + 0.3 - 0.1 + 0.018 = 1.058
    result = spectral_factor_firstsolar(pw, am, coefficients=COEFFS)
    np.testing.assert_allclose(result, [1.0345, 1.058], rtol=1e-12)


@pytest.mark.parametrize("pw, am, pw_used, am_used", [
    (0.01, 1.5, 0.1, 1.5),   # Pw below default minimum 0.1
    (2.0, 0.3, 2.0, 0.58),   # AM below default minimum 0.58
    (2.0, 15.0, 2.0, 10.0),  # AM above default maximum 10
])
def test_default_limits_clip_inputs(pw, am, pw_used, am_used):
    result = spectral_factor_firstsolar(pw, am, coefficients=COEFFS)
    # expected value is the documented equation at the clipped inputs
    np.testing.assert_allclose(result, expected_m(pw_used, am_used),
                               rtol=1e-12)


def test_precipitable_water_above_default_maximum_is_nan():
    pw = np.array([2.0, 8.5])
    result = spectral_factor_firstsolar(pw, 1.5, coefficients=COEFFS)
    # 8.5 > 8 gives nan; 2.0 is unaffected
    np.testing.assert_allclose(result[0], expected_m(2.0, 1.5), rtol=1e-12)
    assert np.isnan(result[1])


@pytest.mark.parametrize("pw, am, limits, pw_used, am_used", [
    (0.5, 1.5, {"min_precipitable_water": 1.0}, 1.0, 1.5),
    (2.0, 1.0, {"min_airmass_absolute": 1.2}, 2.0, 1.2),
    (2.0, 6.0, {"max_airmass_absolute": 5.0}, 2.0, 5.0),
])
def test_user_limits_clip_inputs(pw, am, limits, pw_used, am_used):
    result = spectral_factor_firstsolar(pw, am, coefficients=COEFFS, **limits)
    np.testing.assert_allclose(result, expected_m(pw_used, am_used),
                               rtol=1e-12)


def test_user_maximum_precipitable_water_gives_nan():
    # 4 cm exceeds the user maximum of 3 cm
    result = spectral_factor_firstsolar(4.0, 1.5, coefficients=COEFFS,
                                        max_precipitable_water=3.0)
    assert np.all(np.isnan(result))


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_default_modules_near_unity_at_g173_conditions(module_type):
    # ASTM G173: AM = 1.5, Pw = 1.42 cm. The mismatch factor relative to
    # this reference spectrum is 1; 0.05 allows for regression and tilt error.
    result = spectral_factor_firstsolar(1.42, 1.5, module_type=module_type)
    np.testing.assert_allclose(result, 1.0, atol=0.05)


@pytest.mark.parametrize("first, second", [
    ("monosi", "xsi"),
    ("multisi", "polysi"),
])
def test_module_type_aliases_agree(first, second):
    a = spectral_factor_firstsolar(3.0, 2.5, module_type=first)
    b = spectral_factor_firstsolar(3.0, 2.5, module_type=second)
    np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("module_type", MODULE_TYPES)
def test_module_type_is_case_insensitive(module_type):
    lower = spectral_factor_firstsolar(3.0, 2.5, module_type=module_type)
    upper = spectral_factor_firstsolar(3.0, 2.5,
                                       module_type=module_type.upper())
    np.testing.assert_allclose(lower, upper, rtol=1e-12)


# LOOKS WRONG: `max_airmass_absolute` is described as "minimum absolute airmass", expected "maximum absolute airmass", since larger values are set to it.
# LOOKS WRONG: `module_type` values are listed as 'cdte', 'monosi', 'xsi', 'multisi', 'polysi', expected 'cigs' and 'asi' too, since the list below offers them.
# LOOKS WRONG: default limits are Pw 0.1-8 cm and AMa 0.58-10, but the fit used Pw 0.5-5 cm and AMa 1-5, so the defaults permit unflagged extrapolation.
# LOOKS WRONG: "The module used to calculate the coefficients" is Multi-crystalline Model C, expected this to be limited to 'multisi'/'polysi', since other types use other modules.

# NOT SETTLED: passing both `module_type` and `coefficients` could raise or let one take precedence; which is intended?

# WORDING: "short circuit current :math:`M`  is estimated" is a run-on with a stray symbol; it should read "short circuit current. :math:`M` is estimated".
# WORDING: the "Notes" heading underline "----" is shorter than the heading; it should be "-----".
