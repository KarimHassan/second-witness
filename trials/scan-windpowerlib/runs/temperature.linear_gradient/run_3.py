import numpy as np
import pytest

from windpowerlib.temperature import linear_gradient


def test_hub_above_measurement_height_is_colder():
    temperature = np.array([288.15])
    result = linear_gradient(temperature, 2, 102)
    # 288.15 - 0.0065 * (102 - 2) = 288.15 - 0.65 = 287.50
    np.testing.assert_allclose(result, np.array([287.50]), rtol=0, atol=1e-9)


def test_hub_below_measurement_height_is_warmer():
    temperature = np.array([280.0])
    result = linear_gradient(temperature, 200, 100)
    # 280.0 - 0.0065 * (100 - 200) = 280.0 + 0.65 = 280.65
    np.testing.assert_allclose(result, np.array([280.65]), rtol=0, atol=1e-9)


def test_equal_heights_leave_temperature_unchanged():
    temperature = np.array([267.0, 290.5])
    result = linear_gradient(temperature, 80, 80)
    # 267.0 - 0.0065 * 0 = 267.0; 290.5 - 0.0065 * 0 = 290.5
    np.testing.assert_allclose(
        result, np.array([267.0, 290.5]), rtol=0, atol=1e-9
    )


def test_one_kilometre_difference_gives_six_and_a_half_kelvin():
    temperature = np.array([288.15])
    result = linear_gradient(temperature, 0, 1000)
    # 288.15 - 0.0065 * 1000 = 288.15 - 6.5 = 281.65
    np.testing.assert_allclose(result, np.array([281.65]), rtol=0, atol=1e-9)


def test_array_is_converted_elementwise():
    temperature = np.array([267.0, 268.0, 293.15])
    result = linear_gradient(temperature, 10, 110)
    # 267.0 - 0.0065 * 100 = 266.35
    # 268.0 - 0.65 = 267.35
    # 293.15 - 0.65 = 292.50
    expected = np.array([266.35, 267.35, 292.50])
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_non_integer_heights():
    temperature = np.array([275.0])
    result = linear_gradient(temperature, 2.5, 135.5)
    # 275.0 - 0.0065 * (135.5 - 2.5) = 275.0 - 0.8645 = 274.1355
    np.testing.assert_allclose(result, np.array([274.1355]), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "temperature_height, hub_height, expected",
    [
        # 285.0 - 0.0065 * (50 - 10) = 285.0 - 0.26 = 284.74
        (10, 50, 284.74),
        # 285.0 - 0.0065 * (150 - 10) = 285.0 - 0.91 = 284.09
        (10, 150, 284.09),
        # 285.0 - 0.0065 * (10 - 150) = 285.0 + 0.91 = 285.91
        (150, 10, 285.91),
    ],
)
def test_various_height_pairs(temperature_height, hub_height, expected):
    result = linear_gradient(
        np.array([285.0]), temperature_height, hub_height
    )
    np.testing.assert_allclose(result, np.array([expected]), rtol=0, atol=1e-9)


def test_input_array_is_not_modified():
    temperature = np.array([288.15, 278.15])
    linear_gradient(temperature, 10, 100)
    # the function returns the hub temperature; the measured data stay as given
    np.testing.assert_array_equal(temperature, np.array([288.15, 278.15]))


# LOOKS WRONG: the docstring says the function is used when `temperature_model` is 'temperature_gradient', but I would expect 'linear_gradient', because that matches the function name and, as I recall, the ModelChain option (not verified against the code).
