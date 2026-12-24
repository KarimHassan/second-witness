import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_firstsolar

C = [0.9, -0.02, 0.03, 0.1, -0.05, 0.01]
TYPES = ["cdte", "monosi", "xsi", "multisi", "polysi", "cigs", "asi"]


def model(pw, am, c=C):
    # Documented Eq. 1
    return (c[0] + c[1] * am + c[2] * pw + c[3] * am ** 0.5
            + c[4] * pw ** 0.5 + c[5] * am / pw ** 0.5)


def call(pw, am, **kwargs):
    kwargs.setdefault("coefficients", C)
    return spectral_factor_firstsolar(pw, am, **kwargs)


def test_full_equation_first_point():
    # 0.9 - 0.02*2.25 + 0.03*4 + 0.1*1.5 - 0.05*2 + 0.01*2.25/2
    # = 0.9 - 0.045 + 0.12 + 0.15 - 0.1 + 0.01125 = 1.03625
    np.testing.assert_allclose(call(4.0, 2.25), 1.03625)


def test_full_equation_second_point():
    # 0.9 - 0.02*4 + 0.03*0.25 + 0.1*2 - 0.05*0.5 + 0.01*4/0.5
    # = 0.9 - 0.08 + 0.0075 + 0.2 - 0.025 + 0.08 = 1.0825
    np.testing.assert_allclose(call(0.25, 4.0), 1.0825)


@pytest.mark.parametrize("index, expected", [
    (0, 1.0),    # 1
    (1, 2.25),   # AMa
    (2, 4.0),    # Pw
    (3, 1.5),    # sqrt(2.25)
    (4, 2.0),    # sqrt(4)
    (5, 1.125),  # 2.25 / sqrt(4)
])
def test_each_coefficient_multiplies_its_term(index, expected):
    coefficients = np.zeros(6)
    coefficients[index] = 1.0
    result = call(4.0, 2.25, coefficients=coefficients)
    np.testing.assert_allclose(result, expected)


def test_array_inputs_are_elementwise():
    result = call(np.array([4.0, 0.25]), np.array([2.25, 4.0]))
    # values worked out in the two full-equation tests above
    np.testing.assert_allclose(result, [1.03625, 1.0825])


def test_low_precipitable_water_is_raised_to_default_minimum():
    # Pw = 0.01 is replaced by 0.1
    np.testing.assert_allclose(call(0.01, 2.25), model(0.1, 2.25))


def test_high_precipitable_water_gives_nan():
    # Pw = 9 exceeds 8 -> NaN; Pw = 4 gives 1.03625
    result = call(np.array([9.0, 4.0]), np.array([2.25, 2.25]))
    assert np.isnan(result[0])
    np.testing.assert_allclose(result[1], 1.03625)


def test_low_airmass_is_raised_to_default_minimum():
    # AMa = 0.3 is replaced by 0.58
    np.testing.assert_allclose(call(4.0, 0.3), model(4.0, 0.58))


def test_high_airmass_is_lowered_to_default_maximum():
    # AMa = 15 is replaced by 10
    np.testing.assert_allclose(call(4.0, 15.0), model(4.0, 10.0))


def test_custom_min_precipitable_water():
    # Pw = 0.5 is replaced by 1
    result = call(0.5, 2.25, min_precipitable_water=1.0)
    np.testing.assert_allclose(result, model(1.0, 2.25))


def test_custom_max_precipitable_water():
    # Pw = 4 exceeds 3 -> NaN
    assert np.all(np.isnan(call(4.0, 2.25, max_precipitable_water=3.0)))


def test_custom_min_airmass():
    # AMa = 1 is replaced by 1.5
    result = call(4.0, 1.0, min_airmass_absolute=1.5)
    np.testing.assert_allclose(result, model(4.0, 1.5))


def test_custom_max_airmass():
    # AMa = 4 is replaced by 3
    result = call(4.0, 4.0, max_airmass_absolute=3.0)
    np.testing.assert_allclose(result, model(4.0, 3.0))


@pytest.mark.parametrize("module_type", TYPES)
def test_default_factor_is_near_one_at_g173_conditions(module_type):
    # ASTM G173 reference: AM 1.5, Pw = 1.42 cm, so M should be about 1
    result = spectral_factor_firstsolar(1.42, 1.5, module_type=module_type)
    np.testing.assert_allclose(result, 1.0, atol=0.03)


@pytest.mark.parametrize("module_type", TYPES)
def test_module_type_is_case_insensitive(module_type):
    lower = spectral_factor_firstsolar(2.0, 3.0, module_type=module_type)
    upper = spectral_factor_firstsolar(2.0, 3.0,
                                       module_type=module_type.upper())
    np.testing.assert_allclose(upper, lower)


@pytest.mark.parametrize("first, second", [
    ("monosi", "xsi"),
    ("multisi", "polysi"),
])
def test_module_type_aliases_match(first, second):
    a = spectral_factor_firstsolar(2.0, 3.0, module_type=first)
    b = spectral_factor_firstsolar(2.0, 3.0, module_type=second)
    np.testing.assert_allclose(a, b)


# LOOKS WRONG: `max_airmass_absolute` is described as the "minimum absolute airmass", but it should say maximum, since larger air mass values are set to it.
# LOOKS WRONG: the accepted `module_type` values are listed as 'cdte', 'monosi', 'xsi', 'multisi' and 'polysi', but the list should include 'cigs' and 'asi', which are documented just below.
# LOOKS WRONG: the default limits (Pw 0.1 to 8 cm, AMa 0.58 to 10) go well beyond the stated fitting ranges (Pw 0.5 to 5 cm, AMa 1 to 5), so results can be extrapolations with no stated accuracy.
# LOOKS WRONG: the multicrystalline module is called "anonymous" and also identified as Manufacturer 2 Model C from [3]; one consistent description would be expected.

# NOT SETTLED: both `module_type` and `coefficients` may be supplied; should one take precedence (which one), or is the combination invalid?

# WORDING: "short circuit current :math:`M`  is estimated from" is a run-on with a stray symbol; it should read "short circuit current. :math:`M` is estimated from".
# WORDING: "spectrums are simulated" should be "spectra are simulated".
