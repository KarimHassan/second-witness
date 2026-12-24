import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_sapm


MODULE = {"A0": 0.9, "A1": 0.07, "A2": -0.015, "A3": 0.0015, "A4": -0.00005}


@pytest.mark.parametrize(
    "airmass, expected",
    [
        # 0.9 + 0.07 - 0.015 + 0.0015 - 0.00005 = 0.95645
        (1.0, 0.95645),
        # 0.9 + 0.105 - 0.03375 + 0.0050625 - 0.000253125 = 0.976059375
        (1.5, 0.976059375),
        # 0.9 + 0.14 - 0.06 + 0.012 - 0.0008 = 0.9912
        (2.0, 0.9912),
        # 0.9 + 0.21 - 0.135 + 0.0405 - 0.00405 = 1.01145
        (3.0, 1.01145),
        # 0.9 + 0.35 - 0.375 + 0.1875 - 0.03125 = 1.03125
        (5.0, 1.03125),
    ],
)
def test_scalar_airmass_matches_polynomial(airmass, expected):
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


def test_realistic_module_coefficients():
    module = {"A0": 0.928385, "A1": 0.068093, "A2": -0.0157738,
              "A3": 0.0016606, "A4": -6.93e-05}
    # 0.928385 + 0.1021395 - 0.03549105 + 0.005604525 - 0.00035083125
    # = 1.00028714375
    result = spectral_factor_sapm(1.5, module)
    assert result == pytest.approx(1.00028714375, rel=1e-12)


def test_integer_airmass():
    # 0.9 + 0.14 - 0.06 + 0.012 - 0.0008 = 0.9912
    assert spectral_factor_sapm(2, MODULE) == pytest.approx(0.9912)


def test_array_airmass_is_evaluated_elementwise():
    airmass = np.array([1.0, 2.0, 3.0])
    # AM=1: 0.95645; AM=2: 0.9912; AM=3: 1.01145 (arithmetic as above)
    expected = np.array([0.95645, 0.9912, 1.01145])
    result = spectral_factor_sapm(airmass, MODULE)
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_two_dimensional_airmass_keeps_shape():
    airmass = np.array([[1.0, 1.5], [3.0, 5.0]])
    # AM=1: 0.95645; AM=1.5: 0.976059375; AM=3: 1.01145; AM=5: 1.03125
    expected = np.array([[0.95645, 0.976059375], [1.01145, 1.03125]])
    result = spectral_factor_sapm(airmass, MODULE)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_scalar_nan_airmass_gives_zero():
    # documented: NaN airmass results in 0 output
    assert spectral_factor_sapm(np.nan, MODULE) == 0


def test_nan_in_array_gives_zero_only_at_that_position():
    airmass = np.array([1.0, np.nan, 2.0])
    # AM=1: 0.95645; NaN: documented 0; AM=2: 0.9912
    expected = np.array([0.95645, 0.0, 0.9912])
    result = spectral_factor_sapm(airmass, MODULE)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_extra_module_parameters_are_ignored():
    module = dict(MODULE, B0=1.0, B1=-0.002, FD=1.0)
    # only A0..A4 enter the equation: AM=2 gives 0.9912
    assert spectral_factor_sapm(2.0, module) == pytest.approx(0.9912)


def test_inputs_are_not_modified():
    airmass = np.array([1.0, np.nan, 2.0])
    module = dict(MODULE)
    spectral_factor_sapm(airmass, module)
    np.testing.assert_array_equal(airmass, np.array([1.0, np.nan, 2.0]))
    assert module == MODULE


# LOOKS WRONG: NaN airmass is documented to give 0, I would expect NaN, because the stated polynomial of NaN is undefined and 0 makes missing data look like a real total spectral loss.

# NOT SETTLED: the fourth-order polynomial can be negative for some coefficients at high airmass; should f1 then be returned as computed or limited to zero?
