import numpy as np
import pytest

from skrf.mathFunctions import meter_2_feet

# The documented constant is rounded to 6 significant figures
# (exact: 1 / 0.3048 = 3.280839895...), so compare with rel=1e-6.
REL = 1e-6


def test_default_is_one_meter():
    # 1 m * 3.28084 ft/m = 3.28084 ft
    assert meter_2_feet() == pytest.approx(3.28084, rel=REL)


def test_one_meter():
    # 1 * 3.28084 = 3.28084
    assert meter_2_feet(1) == pytest.approx(3.28084, rel=REL)


def test_integer_input():
    # 10 * 3.28084 = 32.8084
    assert meter_2_feet(10) == pytest.approx(32.8084, rel=REL)


def test_float_input():
    # 2.5 * 3.28084 = 8.2021
    assert meter_2_feet(2.5) == pytest.approx(8.2021, rel=REL)


def test_international_foot_definition():
    # 0.3048 m / 0.3048 m/ft = 1 ft
    assert meter_2_feet(0.3048) == pytest.approx(1.0, rel=REL * 3)


def test_zero():
    # 0 * 3.28084 = 0
    assert meter_2_feet(0) == pytest.approx(0.0, abs=1e-12)


def test_negative_length():
    # -4 * 3.28084 = -13.12336
    assert meter_2_feet(-4) == pytest.approx(-13.12336, rel=REL)


def test_large_value():
    # 1e6 * 3.28084 = 3280840
    assert meter_2_feet(1e6) == pytest.approx(3280840.0, rel=REL)


def test_small_value():
    # 1e-9 * 3.28084 = 3.28084e-9
    assert meter_2_feet(1e-9) == pytest.approx(3.28084e-9, rel=REL, abs=0)


def test_array_input():
    meters = np.array([1.0, 2.0, 100.0])
    # 1*3.28084 = 3.28084, 2*3.28084 = 6.56168, 100*3.28084 = 328.084
    expected = np.array([3.28084, 6.56168, 328.084])
    result = meter_2_feet(meters)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=REL)


def test_2d_array_input():
    meters = np.array([[1.0, 3.0], [5.0, 7.0]])
    # 1*3.28084 = 3.28084, 3*3.28084 = 9.84252
    # 5*3.28084 = 16.4042, 7*3.28084 = 22.96588
    expected = np.array([[3.28084, 9.84252], [16.4042, 22.96588]])
    result = meter_2_feet(meters)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=REL)


def test_list_input():
    # 1*3.28084 = 3.28084, 2*3.28084 = 6.56168
    result = meter_2_feet([1, 2])
    np.testing.assert_allclose(result, [3.28084, 6.56168], rtol=REL)


def test_input_array_not_modified():
    meters = np.array([1.0, 2.0])
    meter_2_feet(meters)
    np.testing.assert_array_equal(meters, np.array([1.0, 2.0]))


# LOOKS WRONG: "1 meter is equal to 0.3.28084 feet", expected "1 meter is equal to 3.28084 feet", because "0.3.28084" is not a valid number and 1 / 0.3048 = 3.28084.
