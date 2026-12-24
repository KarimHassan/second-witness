import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_sapm


def make_module(a0, a1, a2, a3, a4):
    return {"A0": a0, "A1": a1, "A2": a2, "A3": a3, "A4": a4}


REALISTIC = make_module(0.928385, 0.068093, -0.0157738, 0.0016606, -6.93e-05)


@pytest.mark.parametrize(
    "airmass, expected",
    [
        # 0.928385 + 0.068093 - 0.0157738 + 0.0016606 - 0.0000693 = 0.9822955
        (1.0, 0.9822955),
        # 0.928385 + 0.068093*1.5 - 0.0157738*2.25 + 0.0016606*3.375
        # - 0.0000693*5.0625
        # = 0.928385 + 0.1021395 - 0.03549105 + 0.005604525 - 0.00035083125
        # = 1.00028714375
        (1.5, 1.00028714375),
        # 0.928385 + 0.068093*3 - 0.0157738*9 + 0.0016606*27 - 0.0000693*81
        # = 0.928385 + 0.204279 - 0.1419642 + 0.0448362 - 0.0056133
        # = 1.0299227
        (3.0, 1.0299227),
    ],
)
def test_realistic_coefficients(airmass, expected):
    result = spectral_factor_sapm(airmass, REALISTIC)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "coefficients, expected",
    [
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
    ],
)
def test_each_coefficient_multiplies_its_own_power(coefficients, expected):
    result = spectral_factor_sapm(3.0, make_module(*coefficients))
    assert result == pytest.approx(expected)


def test_array_input():
    module = make_module(1.0, 2.0, 3.0, 4.0, 5.0)
    airmass = np.array([1.0, 2.0, 3.0])
    # AM=1: 1 + 2 + 3 + 4 + 5 = 15
    # AM=2: 1 + 4 + 12 + 32 + 80 = 129
    # AM=3: 1 + 6 + 27 + 108 + 405 = 547
    expected = np.array([15.0, 129.0, 547.0])
    result = spectral_factor_sapm(airmass, module)
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_array_keeps_shape():
    module = make_module(1.0, 1.0, 0.0, 0.0, 0.0)
    airmass = np.array([[1.0, 2.0], [3.0, 4.0]])
    # 1 + AM
    expected = np.array([[2.0, 3.0], [4.0, 5.0]])
    result = spectral_factor_sapm(airmass, module)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_scalar_input_gives_scalar_output():
    result = spectral_factor_sapm(1.5, REALISTIC)
    assert np.ndim(result) == 0


def test_nan_airmass_scalar_gives_zero():
    # documented: NaN airmass results in 0
    result = spectral_factor_sapm(np.nan, REALISTIC)
    assert result == 0


def test_nan_airmass_in_array_gives_zero_only_there():
    airmass = np.array([1.0, np.nan, 3.0])
    # AM=1 and AM=3 values as in test_realistic_coefficients; NaN gives 0
    expected = np.array([0.9822955, 0.0, 1.0299227])
    result = spectral_factor_sapm(airmass, REALISTIC)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_extra_module_keys_are_ignored():
    module = dict(REALISTIC, B0=123.0, C0=456.0, Name="example")
    # same as AM=1.5 in test_realistic_coefficients: 1.00028714375
    result = spectral_factor_sapm(1.5, module)
    assert result == pytest.approx(1.00028714375, rel=1e-10)


def test_input_array_is_not_modified():
    airmass = np.array([1.0, np.nan, 3.0])
    original = airmass.copy()
    spectral_factor_sapm(airmass, REALISTIC)
    np.testing.assert_array_equal(airmass, original)


# NOT SETTLED: the polynomial can become negative for some coefficients at high airmass; should f1 then be returned as the negative value or limited to 0?
# WORDING: "SAPM spectral correction functions parameterises" should be "SAPM spectral correction function parameterises".
# WORDING: "Potovoltaic" in reference [3] should be "Photovoltaic".
