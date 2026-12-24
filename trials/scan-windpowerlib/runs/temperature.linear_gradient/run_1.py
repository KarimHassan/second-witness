import numpy as np
import pytest

from windpowerlib.temperature import linear_gradient


def test_hub_above_measurement_height_is_colder():
    result = linear_gradient(np.array([267.0]), 10, 110)
    # 267 - 0.0065 * (110 - 10) = 267 - 0.65 = 266.35
    np.testing.assert_allclose(result, np.array([266.35]), rtol=0, atol=1e-9)


def test_hub_below_measurement_height_is_warmer():
    result = linear_gradient(np.array([280.0]), 200, 100)
    # 280 - 0.0065 * (100 - 200) = 280 + 0.65 = 280.65
    np.testing.assert_allclose(result, np.array([280.65]), rtol=0, atol=1e-9)


def test_equal_heights_leave_temperature_unchanged():
    result = linear_gradient(np.array([250.0, 288.15, 310.0]), 80, 80)
    # T - 0.0065 * (80 - 80) = T
    expected = np.array([250.0, 288.15, 310.0])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_one_kilometre_difference_gives_6_5_kelvin_drop():
    result = linear_gradient(np.array([288.15]), 0, 1000)
    # 288.15 - 0.0065 * (1000 - 0) = 288.15 - 6.5 = 281.65
    np.testing.assert_allclose(result, np.array([281.65]), rtol=0, atol=1e-9)


def test_array_is_converted_elementwise():
    temperature = np.array([267.0, 268.0, 293.5])
    result = linear_gradient(temperature, 2, 135)
    # 0.0065 * (135 - 2) = 0.0065 * 133 = 0.8645
    # 267.0 - 0.8645 = 266.1355
    # 268.0 - 0.8645 = 267.1355
    # 293.5 - 0.8645 = 292.6355
    expected = np.array([266.1355, 267.1355, 292.6355])
    assert result.shape == temperature.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_non_integer_heights():
    result = linear_gradient(np.array([275.0]), 2.5, 98.5)
    # 275 - 0.0065 * (98.5 - 2.5) = 275 - 0.0065 * 96 = 275 - 0.624 = 274.376
    np.testing.assert_allclose(result, np.array([274.376]), rtol=0, atol=1e-9)


def test_integer_temperature_array_is_not_truncated():
    result = linear_gradient(np.array([270, 280]), 10, 100)
    # 0.0065 * (100 - 10) = 0.585
    # 270 - 0.585 = 269.415
    # 280 - 0.585 = 279.415
    expected = np.array([269.415, 279.415])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "temperature_height, hub_height, expected",
    [
        # 285 - 0.0065 * (50 - 10) = 285 - 0.26 = 284.74
        (10, 50, 284.74),
        # 285 - 0.0065 * (150 - 10) = 285 - 0.91 = 284.09
        (10, 150, 284.09),
        # 285 - 0.0065 * (10 - 150) = 285 + 0.91 = 285.91
        (150, 10, 285.91),
    ],
)
def test_various_height_pairs(temperature_height, hub_height, expected):
    result = linear_gradient(
        np.array([285.0]), temperature_height, hub_height
    )
    np.testing.assert_allclose(
        result, np.array([expected]), rtol=0, atol=1e-9
    )


# LOOKS WRONG: the docstring says ModelChain uses this function when `temperature_model` is 'temperature_gradient', I would expect 'linear_gradient', because that is the function's name and the other value may not select it.
