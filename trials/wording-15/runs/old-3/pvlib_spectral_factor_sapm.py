import numpy as np
import pytest

from pvlib.spectrum.mismatch import spectral_factor_sapm


@pytest.fixture
def module():
    return {"A0": 0.9, "A1": 0.1, "A2": -0.02, "A3": 0.003, "A4": -0.0002}


@pytest.mark.parametrize(
    "airmass, expected",
    [
        # 0.9 + 0 + 0 + 0 + 0 = 0.9
        (0.0, 0.9),
        # 0.9 + 0.1 - 0.02 + 0.003 - 0.0002 = 0.9828
        (1.0, 0.9828),
        # 0.9 + 0.15 - 0.02*2.25 + 0.003*3.375 - 0.0002*5.0625 = 1.0141125
        (1.5, 1.0141125),
        # 0.9 + 0.2 - 0.02*4 + 0.003*8 - 0.0002*16 = 1.0408
        (2.0, 1.0408),
        # 0.9 + 0.5 - 0.02*25 + 0.003*125 - 0.0002*625 = 1.15
        (5.0, 1.15),
        # 0.9 + 1.0 - 0.02*100 + 0.003*1000 - 0.0002*10000 = 0.9
        (10.0, 0.9),
    ],
)
def test_scalar_values(module, airmass, expected):
    assert spectral_factor_sapm(airmass, module) == pytest.approx(expected)


@pytest.mark.parametrize(
    "key, expected",
    [
        ("A0", 1.0),   # 2**0 = 1
        ("A1", 2.0),   # 2**1 = 2
        ("A2", 4.0),   # 2**2 = 4
        ("A3", 8.0),   # 2**3 = 8
        ("A4", 16.0),  # 2**4 = 16
    ],
)
def test_each_coefficient_multiplies_its_own_power(key, expected):
    coefficients = {f"A{i}": 0.0 for i in range(5)}
    coefficients[key] = 1.0
    assert spectral_factor_sapm(2.0, coefficients) == pytest.approx(expected)


def test_realistic_coefficients():
    coefficients = {"A0": 0.928385, "A1": 0.068093, "A2": -0.0157738,
                    "A3": 0.0016606, "A4": -6.93e-05}
    # 0.928385 + 0.068093*1.5 - 0.0157738*2.25 + 0.0016606*3.375
    # - 6.93e-05*5.0625
    # = 0.928385 + 0.1021395 - 0.03549105 + 0.005604525 - 0.00035083125
    # = 1.00028714375
    result = spectral_factor_sapm(1.5, coefficients)
    assert result == pytest.approx(1.00028714375, rel=1e-10)


def test_array_input(module):
    airmass = np.array([1.0, 2.0, 5.0])
    # values derived in test_scalar_values
    expected = np.array([0.9828, 1.0408, 1.15])
    result = spectral_factor_sapm(airmass, module)
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_array_keeps_shape(module):
    airmass = np.array([[0.0, 1.0], [2.0, 5.0]])
    # values derived in test_scalar_values
    expected = np.array([[0.9, 0.9828], [1.0408, 1.15]])
    result = spectral_factor_sapm(airmass, module)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_integer_airmass(module):
    # same as airmass 2.0: 1.0408
    assert spectral_factor_sapm(2, module) == pytest.approx(1.0408)


def test_extra_module_keys_are_ignored(module):
    module["B0"] = 123.0
    module["C0"] = 456.0
    # same as airmass 2.0 without the extra keys: 1.0408
    assert spectral_factor_sapm(2.0, module) == pytest.approx(1.0408)


def test_nan_scalar_airmass_gives_zero(module):
    # documented: NaN airmass results in 0
    assert spectral_factor_sapm(np.nan, module) == 0


def test_nan_in_array_gives_zero_only_at_that_position(module):
    airmass = np.array([1.0, np.nan, 2.0])
    # 0.9828, documented 0 for NaN, 1.0408
    expected = np.array([0.9828, 0.0, 1.0408])
    result = spectral_factor_sapm(airmass, module)
    np.testing.assert_allclose(result, expected)


def test_input_array_is_not_modified(module):
    airmass = np.array([1.0, np.nan, 2.0])
    original = airmass.copy()
    spectral_factor_sapm(airmass, module)
    np.testing.assert_array_equal(airmass, original)


# LOOKS WRONG: NaN airmass is documented to give 0, but I would expect NaN, because the polynomial is undefined there and 0 makes missing data look like a real spectral factor.
# LOOKS WRONG: reference [3] says "Potovoltaic Specialists Conference", where "Photovoltaic Specialists Conference" is expected, because it is a misspelling of the conference name.

# NOT SETTLED: at high airmass the fourth order polynomial can become negative for some coefficients; should f1 then be returned as is or limited to zero?
