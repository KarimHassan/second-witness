import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_firstsolar


COEFFS = [0.5, 0.01, 0.02, 0.1, 0.2, 0.004]
MODULE_TYPES = ['cdte', 'monosi', 'xsi', 'multisi', 'polysi', 'cigs', 'asi']


def _call(pw, am, **kwargs):
    kwargs.setdefault('coefficients', COEFFS)
    return spectral_factor_firstsolar(pw, am, **kwargs)


@pytest.mark.parametrize('pw, am, expected', [
    # 0.5 + 0.01*4 + 0.02*1 + 0.1*2 + 0.2*1 + 0.004*4/1 = 0.976
    (1.0, 4.0, 0.976),
    # 0.5 + 0.01*1 + 0.02*4 + 0.1*1 + 0.2*2 + 0.004*1/2 = 1.092
    (4.0, 1.0, 1.092),
    # 0.5 + 0.01*2.25 + 0.02*0.25 + 0.1*1.5 + 0.2*0.5 + 0.004*2.25/0.5
    # = 0.5 + 0.0225 + 0.005 + 0.15 + 0.1 + 0.018 = 0.7955
    (0.25, 2.25, 0.7955),
])
def test_equation_with_user_coefficients(pw, am, expected):
    assert _call(pw, am) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('index, expected', [
    (0, 1.0),      # constant term: 1
    (1, 4.0),      # AMa = 4
    (2, 9.0),      # Pw = 9 (max raised to 20 below)
    (3, 2.0),      # sqrt(AMa) = sqrt(4) = 2
    (4, 3.0),      # sqrt(Pw) = sqrt(9) = 3
    (5, 4.0 / 3),  # AMa / sqrt(Pw) = 4 / 3
])
def test_each_coefficient_multiplies_its_term(index, expected):
    coefficients = np.zeros(6)
    coefficients[index] = 1.0
    result = _call(9.0, 4.0, coefficients=coefficients,
                   max_precipitable_water=20)
    assert result == pytest.approx(expected, rel=1e-10)


def test_array_input():
    result = _call(np.array([1.0, 4.0]), np.array([4.0, 1.0]))
    # values derived in test_equation_with_user_coefficients
    np.testing.assert_allclose(result, [0.976, 1.092], rtol=1e-10)


def test_low_precipitable_water_is_set_to_default_minimum():
    # Pw -> 0.1, AMa = 1:
    # 0.5 + 0.01 + 0.002 + 0.1 + 0.2*0.316227766 + 0.004/0.316227766
    # = 0.612 + 0.0632455532 + 0.0126491106 = 0.6878946638
    result = _call(np.array([0.01]), np.array([1.0]))
    np.testing.assert_allclose(result, [0.6878946638], rtol=1e-9)


def test_high_precipitable_water_is_nan_only_where_exceeded():
    result = _call(np.array([1.0, 9.0]), np.array([4.0, 4.0]))
    assert result[0] == pytest.approx(0.976, rel=1e-10)
    assert np.isnan(result[1])


def test_low_airmass_is_set_to_default_minimum():
    # AMa -> 0.58, Pw = 1:
    # 0.5 + 0.0058 + 0.02 + 0.1*0.7615773106 + 0.2 + 0.004*0.58
    # = 0.8042777311
    result = _call(np.array([1.0]), np.array([0.3]))
    np.testing.assert_allclose(result, [0.8042777311], rtol=1e-9)


def test_high_airmass_is_set_to_default_maximum():
    # AMa -> 10, Pw = 1:
    # 0.5 + 0.1 + 0.02 + 0.1*3.1622776602 + 0.2 + 0.04 = 1.1762277660
    result = _call(np.array([1.0]), np.array([15.0]))
    np.testing.assert_allclose(result, [1.1762277660], rtol=1e-9)


def test_custom_min_precipitable_water():
    # Pw 0.5 -> 1, AMa = 4: 0.976
    result = _call(np.array([0.5]), np.array([4.0]),
                   min_precipitable_water=1.0)
    np.testing.assert_allclose(result, [0.976], rtol=1e-10)


def test_custom_max_precipitable_water():
    result = _call(np.array([4.0]), np.array([1.0]),
                   max_precipitable_water=3.0)
    assert np.isnan(result).all()


def test_custom_min_airmass():
    # AMa 1 -> 2.25, Pw = 1:
    # 0.5 + 0.0225 + 0.02 + 0.15 + 0.2 + 0.009 = 0.9015
    result = _call(np.array([1.0]), np.array([1.0]),
                   min_airmass_absolute=2.25)
    np.testing.assert_allclose(result, [0.9015], rtol=1e-10)


def test_custom_max_airmass():
    # AMa 9 -> 4, Pw = 1: 0.976
    result = _call(np.array([1.0]), np.array([9.0]),
                   max_airmass_absolute=4.0)
    np.testing.assert_allclose(result, [0.976], rtol=1e-10)


@pytest.mark.parametrize('module_type', MODULE_TYPES)
def test_default_coefficients_follow_equation_form(module_type):
    am, pw = np.meshgrid([1.0, 1.5, 2.0, 3.0, 5.0],
                         [0.5, 1.0, 2.0, 3.0, 5.0])
    am, pw = am.ravel(), pw.ravel()
    result = spectral_factor_firstsolar(pw, am, module_type=module_type)
    # columns are the six terms of the documented equation
    terms = np.column_stack([np.ones_like(am), am, pw, np.sqrt(am),
                             np.sqrt(pw), am / np.sqrt(pw)])
    fitted = np.linalg.lstsq(terms, result, rcond=None)[0]
    np.testing.assert_allclose(terms @ fitted, result, rtol=0, atol=1e-9)


@pytest.mark.parametrize('module_type', MODULE_TYPES)
def test_modifier_near_unity_at_g173_conditions(module_type):
    # ASTM G173 reference spectrum: AM 1.5, Pw about 1.42 cm.
    # Mismatch relative to the reference spectrum is therefore about 1.
    result = spectral_factor_firstsolar(1.42, 1.5, module_type=module_type)
    assert result == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize('first, second', [
    ('monosi', 'xsi'),
    ('multisi', 'polysi'),
    ('cdte', 'CdTe'),
    ('cigs', 'CIGS'),
    ('asi', 'ASI'),
])
def test_module_type_aliases_and_case(first, second):
    pw = np.array([0.5, 1.42, 4.0])
    am = np.array([1.0, 1.5, 4.0])
    np.testing.assert_allclose(
        spectral_factor_firstsolar(pw, am, module_type=first),
        spectral_factor_firstsolar(pw, am, module_type=second),
        rtol=1e-12)


# LOOKS WRONG: `max_airmass_absolute` is described as "minimum absolute airmass"; it should say "maximum", since larger values are set to it.
# LOOKS WRONG: `module_type` values are listed as 'cdte', 'monosi', 'xsi', 'multisi', 'polysi', but the bullets also offer 'cigs' and 'asi'; the value list should include both.
# LOOKS WRONG: the sentence tying "the module used" to multi-Si Manufacturer 2 Model C follows the a-Si bullet as if general; it should sit under 'multisi'/'polysi', since CIGS and a-Si are attributed to other data in [4].

# NOT SETTLED: passing both `module_type` and `coefficients` could be rejected or one could take precedence; which is intended?
