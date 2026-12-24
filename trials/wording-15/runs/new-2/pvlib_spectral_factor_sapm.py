import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_sapm

# Illustrative coefficients, chosen so that each term affects the result
MODULE = {"A0": 0.9, "A1": 0.1, "A2": -0.03, "A3": 0.004, "A4": -0.0002}


@pytest.mark.parametrize(
    "airmass, expected",
    [
        # 0.9 + 0.1 - 0.03 + 0.004 - 0.0002 = 0.9738
        (1.0, 0.9738),
        # 0.9 + 0.15 - 0.0675 + 0.0135 - 0.0010125 = 0.9949875
        (1.5, 0.9949875),
        # 0.9 + 0.2 - 0.12 + 0.032 - 0.0032 = 1.0088
        (2.0, 1.0088),
        # 0.9 + 0.3 - 0.27 + 0.108 - 0.0162 = 1.0218
        (3.0, 1.0218),
        # 0.9 + 0.5 - 0.75 + 0.5 - 0.125 = 1.025
        (5.0, 1.025),
    ],
)
def test_scalar_airmass(airmass, expected):
    result = spectral_factor_sapm(airmass, MODULE)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "key, expected",
    [
        ("A0", 1.0),   # 1 * 2**0 = 1
        ("A1", 2.0),   # 1 * 2**1 = 2
        ("A2", 4.0),   # 1 * 2**2 = 4
        ("A3", 8.0),   # 1 * 2**3 = 8
        ("A4", 16.0),  # 1 * 2**4 = 16
    ],
)
def test_each_coefficient_multiplies_its_own_power(key, expected):
    module = {"A0": 0.0, "A1": 0.0, "A2": 0.0, "A3": 0.0, "A4": 0.0}
    module[key] = 1.0
    assert spectral_factor_sapm(2.0, module) == pytest.approx(expected)


def test_integer_airmass():
    # 0.9 + 0.2 - 0.12 + 0.032 - 0.0032 = 1.0088
    assert spectral_factor_sapm(2, MODULE) == pytest.approx(1.0088)


def test_array_airmass():
    result = spectral_factor_sapm(np.array([1.0, 2.0, 3.0]), MODULE)
    # AM=1: 0.9738; AM=2: 1.0088; AM=3: 1.0218 (arithmetic as above)
    np.testing.assert_allclose(result, [0.9738, 1.0088, 1.0218], rtol=1e-12)


def test_two_dimensional_airmass_keeps_shape():
    airmass = np.array([[1.0, 1.5], [3.0, 5.0]])
    result = spectral_factor_sapm(airmass, MODULE)
    # arithmetic as in test_scalar_airmass
    expected = np.array([[0.9738, 0.9949875], [1.0218, 1.025]])
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_nan_scalar_airmass_gives_zero():
    # documented: NaN airmass results in 0 output
    assert spectral_factor_sapm(np.nan, MODULE) == 0


def test_nan_in_array_airmass_gives_zero_only_there():
    result = spectral_factor_sapm(np.array([1.0, np.nan, 3.0]), MODULE)
    # AM=1: 0.9738; NaN: 0 (documented); AM=3: 1.0218
    np.testing.assert_allclose(result, [0.9738, 0.0, 1.0218], rtol=1e-12)


def test_extra_module_parameters_are_ignored():
    module = dict(MODULE, B0=5.0, C0=7.0)
    # 0.9 + 0.2 - 0.12 + 0.032 - 0.0032 = 1.0088
    assert spectral_factor_sapm(2.0, module) == pytest.approx(1.0088)


# NOT SETTLED: the polynomial can go negative for ordinary coefficients at high airmass, so should f1 then be returned as is or clipped to zero?
# NOT SETTLED: for a multi-module DataFrame, should modules be rows or columns (as returned by retrieve_sam), and what output shape results with array airmass?
# WORDING: "Potovoltaic" in reference [3] should be "Photovoltaic".
# WORDING: "The SAPM spectral correction functions parameterises" should be "The SAPM spectral correction function parameterises".
