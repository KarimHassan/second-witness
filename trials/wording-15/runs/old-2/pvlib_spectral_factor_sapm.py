import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_sapm


def make_module(a0, a1, a2, a3, a4):
    return {'A0': a0, 'A1': a1, 'A2': a2, 'A3': a3, 'A4': a4}


MODULE = make_module(0.928385, 0.068093, -0.0157738, 0.0016606, -6.93e-05)


@pytest.mark.parametrize('airmass, expected', [
    # 0.928385 + 0.068093 - 0.0157738 + 0.0016606 - 0.0000693 = 0.9822955
    (1.0, 0.9822955),
    # 0.928385 + 0.1021395 - 0.03549105 + 0.005604525 - 0.00035083125
    # = 1.00028714375
    (1.5, 1.00028714375),
    # 0.928385 + 0.136186 - 0.0630952 + 0.0132848 - 0.0011088 = 1.0136518
    (2.0, 1.0136518),
    # 0.928385 + 0.340465 - 0.394345 + 0.207575 - 0.0433125 = 1.0387675
    (5.0, 1.0387675),
])
def test_scalar_realistic_coefficients(airmass, expected):
    result = spectral_factor_sapm(airmass, MODULE)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('coefficients, expected', [
    # 1 * 3**0 = 1
    ((1, 0, 0, 0, 0), 1.0),
    # 1 * 3**1 = 3
    ((0, 1, 0, 0, 0), 3.0),
    # 1 * 3**2 = 9
    ((0, 0, 1, 0, 0), 9.0),
    # 1 * 3**3 = 27
    ((0, 0, 0, 1, 0), 27.0),
    # 1 * 3**4 = 81
    ((0, 0, 0, 0, 1), 81.0),
])
def test_each_coefficient_multiplies_its_own_power(coefficients, expected):
    result = spectral_factor_sapm(3.0, make_module(*coefficients))
    assert result == pytest.approx(expected)


def test_all_terms_are_summed():
    module = make_module(1.0, 0.5, 0.25, 0.125, 0.0625)
    # 1 + 0.5*2 + 0.25*4 + 0.125*8 + 0.0625*16 = 1 + 1 + 1 + 1 + 1 = 5
    assert spectral_factor_sapm(2.0, module) == pytest.approx(5.0)


def test_integer_airmass():
    module = make_module(1.0, 0.5, 0.25, 0.125, 0.0625)
    # 1 + 0.5*4 + 0.25*16 + 0.125*64 + 0.0625*256 = 1 + 2 + 4 + 8 + 16 = 31
    assert spectral_factor_sapm(4, module) == pytest.approx(31.0)


def test_array_input():
    airmass = np.array([1.0, 1.5, 2.0, 5.0])
    # values as derived in test_scalar_realistic_coefficients
    expected = np.array([0.9822955, 1.00028714375, 1.0136518, 1.0387675])
    result = spectral_factor_sapm(airmass, MODULE)
    assert result.shape == airmass.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_two_dimensional_array_keeps_shape():
    airmass = np.array([[1.0, 1.5], [2.0, 5.0]])
    # values as derived in test_scalar_realistic_coefficients
    expected = np.array([[0.9822955, 1.00028714375],
                         [1.0136518, 1.0387675]])
    result = spectral_factor_sapm(airmass, MODULE)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_scalar_nan_airmass_gives_zero():
    # documented: nan airmass results in 0 output
    assert spectral_factor_sapm(np.nan, MODULE) == 0


def test_nan_in_array_gives_zero_only_at_that_position():
    airmass = np.array([1.0, np.nan, 2.0])
    # AM 1: 0.9822955; nan: 0 (documented); AM 2: 1.0136518
    expected = np.array([0.9822955, 0.0, 1.0136518])
    result = spectral_factor_sapm(airmass, MODULE)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_input_array_is_not_modified():
    airmass = np.array([1.0, np.nan, 2.0])
    original = airmass.copy()
    spectral_factor_sapm(airmass, MODULE)
    np.testing.assert_array_equal(airmass, original)


def test_extra_module_keys_are_ignored():
    module = dict(MODULE, B0=100.0, C0=100.0, Name='example')
    # same as AM 1.5 above: 1.00028714375
    result = spectral_factor_sapm(1.5, module)
    assert result == pytest.approx(1.00028714375, rel=1e-10)


# LOOKS WRONG: reference [3] says "Potovoltaic Specialists Conference", I would expect "Photovoltaic Specialists Conference", as this is a misspelling in the conference name.

# NOT SETTLED: the equation can give a negative f1 for some coefficients and air masses; should that value be returned as is or limited to zero?
# NOT SETTLED: a DataFrame is allowed for `module`, but its layout is not stated; are parameters in columns or in the index, and how should several modules combine with an airmass array?
