import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_sapm


# Distinct magnitudes, so that swapped coefficients change the result
MODULE = {"A0": 1.0, "A1": 0.1, "A2": 0.01, "A3": 0.001, "A4": 0.0001}


def test_scalar_airmass_two():
    # 1 + 0.1*2 + 0.01*4 + 0.001*8 + 0.0001*16
    # = 1 + 0.2 + 0.04 + 0.008 + 0.0016 = 1.2496
    assert spectral_factor_sapm(2.0, MODULE) == pytest.approx(1.2496)


def test_scalar_airmass_three():
    # 1 + 0.1*3 + 0.01*9 + 0.001*27 + 0.0001*81
    # = 1 + 0.3 + 0.09 + 0.027 + 0.0081 = 1.4251
    assert spectral_factor_sapm(3.0, MODULE) == pytest.approx(1.4251)


def test_integer_airmass():
    # same arithmetic as airmass 2.0: 1.2496
    assert spectral_factor_sapm(2, MODULE) == pytest.approx(1.2496)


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


def test_mixed_sign_coefficients():
    module = {"A0": 0.928, "A1": 0.068, "A2": -0.0077,
              "A3": 0.0001, "A4": -0.000002}
    # 0.928 + 0.068*1.5 - 0.0077*2.25 + 0.0001*3.375 - 0.000002*5.0625
    # = 0.928 + 0.102 - 0.017325 + 0.0003375 - 0.000010125
    # = 1.013002375
    result = spectral_factor_sapm(1.5, module)
    assert result == pytest.approx(1.013002375)


def test_array_airmass():
    airmass = np.array([1.0, 2.0, 3.0])
    # AM=1: 1 + 0.1 + 0.01 + 0.001 + 0.0001 = 1.1111
    # AM=2: 1 + 0.2 + 0.04 + 0.008 + 0.0016 = 1.2496
    # AM=3: 1 + 0.3 + 0.09 + 0.027 + 0.0081 = 1.4251
    expected = np.array([1.1111, 1.2496, 1.4251])
    result = spectral_factor_sapm(airmass, MODULE)
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_airmass_keeps_shape():
    airmass = np.array([[1.0, 2.0], [3.0, 1.0]])
    # AM=1: 1.1111, AM=2: 1.2496, AM=3: 1.4251 (arithmetic as above)
    expected = np.array([[1.1111, 1.2496], [1.4251, 1.1111]])
    result = spectral_factor_sapm(airmass, MODULE)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_nan_scalar_airmass_gives_zero():
    # documented: nan airmass results in 0 output
    assert spectral_factor_sapm(np.nan, MODULE) == pytest.approx(0.0)


def test_nan_in_array_gives_zero_only_at_that_position():
    airmass = np.array([1.0, np.nan, 3.0])
    # AM=1: 1.1111; nan: 0 (documented); AM=3: 1.4251
    expected = np.array([1.1111, 0.0, 1.4251])
    result = spectral_factor_sapm(airmass, MODULE)
    np.testing.assert_allclose(result, expected)


def test_input_array_is_not_modified():
    airmass = np.array([1.0, np.nan, 3.0])
    spectral_factor_sapm(airmass, MODULE)
    np.testing.assert_array_equal(airmass, np.array([1.0, np.nan, 3.0]))


# NOT SETTLED: a DataFrame is allowed for `module`, but its layout and the output shape for several modules are not stated; should A0-A4 be rows or columns, and how do multiple modules combine with an array of airmass?

# WORDING: "IEEE Potovoltaic Specialists Conference" should read "IEEE Photovoltaic Specialists Conference".
# WORDING: "The SAPM spectral correction functions parameterises" should read "The SAPM spectral correction function parameterises".
