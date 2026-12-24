# generated: astra / informed / pvsyst-wind
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_default_parameters():
    expected = 37.93103448275862  # 10 + 0.9 * 1000 * (1 - 0.1) / 29
    assert pvsyst_cell(1000, 10) == pytest.approx(expected)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 47.93103448275862),  # 20 + 0.9 * 1000 * (1 - 0.1) / 29
        (15.0, 74.0),  # 20 + 0.9 * 1000 * (1 - 0.1) / 15
        (20.0, 60.5),  # 20 + 0.9 * 1000 * (1 - 0.1) / 20
    ],
)
def test_mounting_configurations(u_c, expected):
    assert pvsyst_cell(1000, 20, u_c=u_c, u_v=0.0) == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 56.0),  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 0)
        (0.5, 52.0),  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 0.5)
        (1.0, 48.8),  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 1)
        (2.0, 44.0),  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 2)
        (4.0, 38.0),  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 4)
        (8.0, 32.0),  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 8)
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    actual = pvsyst_cell(
        1000, 20, wind_speed=wind_speed, u_c=20.0, u_v=5.0,
        module_efficiency=0.2, alpha_absorption=0.9,
    )
    assert actual == pytest.approx(expected)


def test_default_wind_speed_with_nonzero_wind_coefficient():
    expected = 50.92  # 25 + 0.9 * 800 * (1 - 0.1) / (20 + 5 * 1)
    assert pvsyst_cell(800, 25, u_c=20.0, u_v=5.0) == pytest.approx(expected)


def test_zero_wind_with_default_loss_coefficients():
    expected = 28.1  # 20 + 0.9 * 290 * (1 - 0.1) / (29 + 0 * 0)
    assert pvsyst_cell(290, 20, wind_speed=0.0) == pytest.approx(expected)


def test_zero_irradiance_returns_ambient_temperature():
    expected = -12.5  # -12.5 + 0.9 * 0 * (1 - 0.1) / (20 + 5 * 3)
    actual = pvsyst_cell(0, -12.5, wind_speed=3.0, u_c=20.0, u_v=5.0)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "efficiency, absorption, expected",
    [
        (0.0, 1.0, 65.0),  # 25 + 1.0 * 800 * (1 - 0.0) / 20
        (0.2, 0.75, 49.0),  # 25 + 0.75 * 800 * (1 - 0.2) / 20
        (0.25, 0.8, 49.0),  # 25 + 0.8 * 800 * (1 - 0.25) / 20
        (1.0, 0.9, 25.0),  # 25 + 0.9 * 800 * (1 - 1.0) / 20
        (0.1, 0.0, 25.0),  # 25 + 0.0 * 800 * (1 - 0.1) / 20
    ],
)
def test_efficiency_and_absorption(efficiency, absorption, expected):
    actual = pvsyst_cell(
        800, 25, u_c=20.0, module_efficiency=efficiency,
        alpha_absorption=absorption,
    )
    assert actual == pytest.approx(expected)


def test_combined_nondefault_parameters():
    expected = 12.0  # -5 + 0.8 * 750 * (1 - 0.15) / (18 + 4 * 3)
    actual = pvsyst_cell(
        poa_global=750, temp_air=-5, wind_speed=3.0,
        u_c=18.0, u_v=4.0, module_efficiency=0.15, alpha_absorption=0.8,
    )
    assert actual == pytest.approx(expected)


def test_vectorized_weather_inputs():
    irradiance = np.array([0.0, 400.0, 800.0, 1000.0])
    ambient = np.array([-5.0, 10.0, 20.0, 30.0])
    wind = np.array([1.0, 0.5, 2.0, 4.0])
    expected = np.array([
        -5.0,  # -5 + 0.9 * 0 * (1 - 0.2) / (20 + 5 * 1)
        22.8,  # 10 + 0.9 * 400 * (1 - 0.2) / (20 + 5 * 0.5)
        39.2,  # 20 + 0.9 * 800 * (1 - 0.2) / (20 + 5 * 2)
        48.0,  # 30 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 4)
    ])
    actual = pvsyst_cell(
        irradiance, ambient, wind_speed=wind, u_c=20.0, u_v=5.0,
        module_efficiency=0.2,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_vectorized_efficiency_and_absorption():
    efficiency = np.array([0.0, 0.1, 0.2, 0.25])
    absorption = np.array([0.9, 0.8, 0.75, 1.0])
    expected = np.array([
        56.0,  # 20 + 0.9 * 800 * (1 - 0.0) / 20
        48.8,  # 20 + 0.8 * 800 * (1 - 0.1) / 20
        44.0,  # 20 + 0.75 * 800 * (1 - 0.2) / 20
        50.0,  # 20 + 1.0 * 800 * (1 - 0.25) / 20
    ])
    actual = pvsyst_cell(
        800, 20, u_c=20.0, module_efficiency=efficiency,
        alpha_absorption=absorption,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_broadcast_irradiance_and_wind_speed():
    irradiance = np.array([[500.0], [1000.0]])
    wind = np.array([1.0, 2.0, 4.0])
    expected = np.array([
        [
            34.4,  # 20 + 0.9 * 500 * (1 - 0.2) / (20 + 5 * 1)
            32.0,  # 20 + 0.9 * 500 * (1 - 0.2) / (20 + 5 * 2)
            29.0,  # 20 + 0.9 * 500 * (1 - 0.2) / (20 + 5 * 4)
        ],
        [
            48.8,  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 1)
            44.0,  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 2)
            38.0,  # 20 + 0.9 * 1000 * (1 - 0.2) / (20 + 5 * 4)
        ],
    ])
    actual = pvsyst_cell(
        irradiance, 20, wind_speed=wind, u_c=20.0, u_v=5.0,
        module_efficiency=0.2,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
