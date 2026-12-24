# generated: astra / doc-only / temperature.pvsyst_cell
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_documented_example():
    expected = 37.93103448275862  # 10 + 0.9 * 1000 * (1 - 0.1) / 29
    assert pvsyst_cell(1000, 10) == pytest.approx(expected)


@pytest.mark.parametrize(
    "u_c, expected",
    [
        (29.0, 47.3448275862069),  # 25 + 0.9 * 800 * (1 - 0.1) / 29
        (15.0, 68.2),  # 25 + 0.9 * 800 * (1 - 0.1) / 15
        (20.0, 57.4),  # 25 + 0.9 * 800 * (1 - 0.1) / 20
    ],
    ids=["freestanding", "insulated", "semi_integrated"],
)
def test_mounting_configurations(u_c, expected):
    actual = pvsyst_cell(800, 25, u_c=u_c, u_v=0.0)
    assert actual == pytest.approx(expected)


def test_default_wind_speed():
    expected = 47.0  # 20 + 0.9 * 1000 * (1 - 0.1) / (25 + 5 * 1)
    actual = pvsyst_cell(1000, 20, u_c=25.0, u_v=5.0)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "wind_speed, expected",
    [
        (0.0, 46.0),  # 10 + 0.8 * 1000 * (1 - 0.19) / (18 + 4 * 0)
        (1.5, 37.0),  # 10 + 0.8 * 1000 * (1 - 0.19) / (18 + 4 * 1.5)
        (4.5, 28.0),  # 10 + 0.8 * 1000 * (1 - 0.19) / (18 + 4 * 4.5)
        (9.0, 22.0),  # 10 + 0.8 * 1000 * (1 - 0.19) / (18 + 4 * 9)
    ],
)
def test_wind_dependent_heat_loss(wind_speed, expected):
    actual = pvsyst_cell(
        poa_global=1000,
        temp_air=10,
        wind_speed=wind_speed,
        u_c=18.0,
        u_v=4.0,
        module_efficiency=0.19,
        alpha_absorption=0.8,
    )
    assert actual == pytest.approx(expected)


def test_fractional_inputs_and_negative_ambient_temperature():
    expected = -7.25 + 598.5 / 27.25  # -7.25 + 0.84 * 937.5 * (1 - 0.24) / (18.5 + 3.5 * 2.5)
    actual = pvsyst_cell(
        937.5, -7.25, 2.5, 18.5, 3.5, 0.24, 0.84
    )
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, efficiency, absorption, expected",
    [
        (0.0, 0.2, 0.85, -12.5),  # -12.5 + 0.85 * 0 * (1 - 0.2) / 25
        (750.0, 1.0, 0.85, -12.5),  # -12.5 + 0.85 * 750 * (1 - 1) / 25
        (750.0, 0.2, 0.0, -12.5),  # -12.5 + 0 * 750 * (1 - 0.2) / 25
        (750.0, 0.0, 0.85, 13.0),  # -12.5 + 0.85 * 750 * (1 - 0) / 25
        (750.0, 0.2, 1.0, 11.5),  # -12.5 + 1 * 750 * (1 - 0.2) / 25
        (750.0, 0.0, 1.0, 17.5),  # -12.5 + 1 * 750 * (1 - 0) / 25
    ],
)
def test_irradiance_and_fraction_boundaries(
    irradiance, efficiency, absorption, expected
):
    actual = pvsyst_cell(
        irradiance,
        -12.5,
        wind_speed=2.0,
        u_c=19.0,
        u_v=3.0,  # 19 + 3 * 2 = 25
        module_efficiency=efficiency,
        alpha_absorption=absorption,
    )
    assert actual == pytest.approx(expected)


def test_default_efficiency_with_custom_absorption():
    expected = 43.0  # 25 + 0.58 * 1000 * (1 - 0.1) / 29
    actual = pvsyst_cell(1000, 25, alpha_absorption=0.58)
    assert actual == pytest.approx(expected)


def test_default_absorption_with_custom_efficiency():
    expected = 47.5  # 25 + 0.9 * 1000 * (1 - 0.275) / 29
    actual = pvsyst_cell(1000, 25, module_efficiency=0.275)
    assert actual == pytest.approx(expected)


def test_default_heat_loss_is_independent_of_wind():
    wind_speed = np.array([0.0, 1.0, 3.5, 12.0])
    expected = np.full(4, 36.2)  # 20 + 0.9 * 580 * (1 - 0.1) / (29 + 0 * WS)
    actual = pvsyst_cell(580, 20, wind_speed=wind_speed)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_vectorized_irradiance_and_ambient_temperature():
    irradiance = np.array([0, 100, 500, 1000, 1200])
    temp_air = np.array([-15, -5, 0, 25, 40])
    expected = np.array([
        -15.0,  # -15 + 0.9 * 0 * (1 - 0.1) / 20
        -0.95,  # -5 + 0.9 * 100 * (1 - 0.1) / 20
        20.25,  # 0 + 0.9 * 500 * (1 - 0.1) / 20
        65.5,  # 25 + 0.9 * 1000 * (1 - 0.1) / 20
        88.6,  # 40 + 0.9 * 1200 * (1 - 0.1) / 20
    ])
    actual = pvsyst_cell(irradiance, temp_air, u_c=20.0)
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_broadcasting_numeric_inputs():
    irradiance = np.array([[420.0], [840.0]])
    temp_air = np.array([-10.0, 5.0, 20.0])
    wind_speed = np.array([0.0, 2.0, 5.0])
    efficiency = np.array([0.0, 0.2, 0.25])
    absorption = np.array([[0.75], [0.9]])
    expected = np.array([
        [
            11.0,  # -10 + 0.75 * 420 * (1 - 0) / (15 + 3 * 0)
            17.0,  # 5 + 0.75 * 420 * (1 - 0.2) / (15 + 3 * 2)
            27.875,  # 20 + 0.75 * 420 * (1 - 0.25) / (15 + 3 * 5)
        ],
        [
            40.4,  # -10 + 0.9 * 840 * (1 - 0) / (15 + 3 * 0)
            33.8,  # 5 + 0.9 * 840 * (1 - 0.2) / (15 + 3 * 2)
            38.9,  # 20 + 0.9 * 840 * (1 - 0.25) / (15 + 3 * 5)
        ],
    ])
    actual = pvsyst_cell(
        irradiance,
        temp_air,
        wind_speed=wind_speed,
        u_c=15.0,
        u_v=3.0,
        module_efficiency=efficiency,
        alpha_absorption=absorption,
    )
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
