import numpy as np
import pytest

from windpowerlib.temperature import linear_gradient


def test_hub_above_measurement_height_cools():
    result = linear_gradient(np.array([290.0]), 2.0, 102.0)
    # 290 - 0.0065 * (102 - 2) = 290 - 0.65 = 289.35
    np.testing.assert_allclose(result, np.array([289.35]), rtol=0, atol=1e-9)


def test_hub_below_measurement_height_warms():
    result = linear_gradient(np.array([280.0]), 200.0, 100.0)
    # 280 - 0.0065 * (100 - 200) = 280 + 0.65 = 280.65
    np.testing.assert_allclose(result, np.array([280.65]), rtol=0, atol=1e-9)


def test_equal_heights_leave_temperature_unchanged():
    result = linear_gradient(np.array([267.0, 283.5]), 80.0, 80.0)
    # T - 0.0065 * (80 - 80) = T
    expected = np.array([267.0, 283.5])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_gradient_is_6_5_kelvin_per_kilometre():
    result = linear_gradient(np.array([288.15]), 0.0, 1000.0)
    # 288.15 - 0.0065 * 1000 = 288.15 - 6.5 = 281.65
    np.testing.assert_allclose(result, np.array([281.65]), rtol=0, atol=1e-9)


def test_array_is_computed_elementwise():
    temperature = np.array([267.0, 268.0, 300.0])
    result = linear_gradient(temperature, 10.0, 130.0)
    # 0.0065 * (130 - 10) = 0.78
    # 267 - 0.78 = 266.22; 268 - 0.78 = 267.22; 300 - 0.78 = 299.22
    expected = np.array([266.22, 267.22, 299.22])
    assert result.shape == (3,)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_non_integer_heights():
    result = linear_gradient(np.array([275.0]), 2.5, 135.5)
    # 275 - 0.0065 * (135.5 - 2.5) = 275 - 0.8645 = 274.1355
    np.testing.assert_allclose(result, np.array([274.1355]), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "temperature_height, hub_height, expected",
    [
        # 285 - 0.0065 * (50 - 10) = 285 - 0.26 = 284.74
        (10.0, 50.0, 284.74),
        # 285 - 0.0065 * (150 - 10) = 285 - 0.91 = 284.09
        (10.0, 150.0, 284.09),
        # 285 - 0.0065 * (10 - 150) = 285 + 0.91 = 285.91
        (150.0, 10.0, 285.91),
    ],
)
def test_various_height_pairs(temperature_height, hub_height, expected):
    result = linear_gradient(np.array([285.0]), temperature_height, hub_height)
    np.testing.assert_allclose(result, np.array([expected]), rtol=0, atol=1e-9)


def test_input_array_is_not_modified():
    temperature = np.array([290.0, 280.0])
    linear_gradient(temperature, 2.0, 102.0)
    np.testing.assert_array_equal(temperature, np.array([290.0, 280.0]))


# LOOKS WRONG: the docstring says ModelChain uses this function when `temperature_model` is 'temperature_gradient', but I would expect 'linear_gradient', matching the function name and the option name I recall from windpowerlib's ModelChain.
