# generated: astra / undocumented / pvwatts-scale
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


def test_standard_test_conditions():
    assert pvwatts_dc(1000, 25, 300, -0.004) == pytest.approx(300)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0, 0),
        (50, 15),
        (200, 60),
        (500, 150),
        (800, 240),
        (1000, 300),
        (1200, 360),
    ],
)
def test_irradiance_scaling(irradiance, expected):
    result = pvwatts_dc(irradiance, 25, 300, -0.004)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, expected",
    [
        (-25, 360),
        (0, 330),
        (25, 300),
        (50, 270),
        (75, 240),
    ],
)
def test_temperature_dependence(temp_cell, expected):
    result = pvwatts_dc(1000, temp_cell, 300, -0.004)
    assert result == pytest.approx(expected)


def test_custom_reference_temperature():
    result = pvwatts_dc(800, 45, 400, -0.005, temp_ref=20)
    assert result == pytest.approx(280)


def test_zero_temperature_coefficient():
    temperatures = np.array([-20, 0, 25, 60, 100])
    result = pvwatts_dc(750, temperatures, 400, 0)
    np.testing.assert_allclose(result, np.full(5, 300.0))


def test_positive_temperature_coefficient():
    result = pvwatts_dc(500, 45, 400, 0.005)
    assert result == pytest.approx(220)


def test_zero_rated_power():
    result = pvwatts_dc(np.array([0, 200, 1000, 1200]), 35, 0, -0.004)
    np.testing.assert_array_equal(result, np.zeros(4))


def test_array_inputs():
    irradiance = np.array([0, 250, 500, 800, 1000])
    temperatures = np.array([25, 0, 25, 50, 75])
    result = pvwatts_dc(irradiance, temperatures, 400, -0.004)
    np.testing.assert_allclose(result, [0, 110, 200, 288, 320])


def test_broadcasting():
    irradiance = np.array([[500], [1000]])
    temperatures = np.array([0, 25, 50])
    result = pvwatts_dc(irradiance, temperatures, 400, -0.004)
    expected = np.array([[220, 200, 180], [440, 400, 360]])
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0, 0),
        (50, 22.65625),
        (100, 62.5),
        (150, 110.15625),
        (200, 160),
        (400, 370),
        (600, 580),
        (800, 790),
        (1000, 1000),
        (1200, 1210),
    ],
)
def test_marion_correction(irradiance, expected):
    result = pvwatts_dc(irradiance, 25, 1000, -0.004, k=0.04)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (199, 159.000000025),
        (200, 160),
        (201, 161.05),
        (999, 998.95),
        (1000, 1000),
        (1001, 1001.05),
    ],
)
def test_marion_correction_boundaries(irradiance, expected):
    result = pvwatts_dc(irradiance, 25, 1000, -0.004, k=0.04)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_marion_correction_with_temperature_adjustment():
    result = pvwatts_dc(600, 50, 400, -0.004, k=0.04)
    assert result == pytest.approx(208)


def test_marion_correction_with_custom_reference_temperature():
    result = pvwatts_dc(100, 40, 400, -0.005, temp_ref=20, k=0.04)
    assert result == pytest.approx(21)


def test_marion_correction_clips_negative_power():
    irradiance = np.array([0, 10, 50, 100, 200])
    result = pvwatts_dc(irradiance, 25, 1000, -0.004, k=0.1)
    np.testing.assert_allclose(result, [0, 0, 0, 6.25, 100])


def test_marion_correction_cap():
    irradiance = np.array([100, 200, 600, 999, 1000, 1001, 1200])
    result = pvwatts_dc(
        irradiance, 25, 1000, -0.004, k=0.04, cap_adjustment=True
    )
    np.testing.assert_allclose(
        result, [62.5, 160, 580, 998.95, 1000, 1001, 1200]
    )


def test_zero_correction_coefficient():
    irradiance = np.array([0, 100, 200, 500, 1000, 1200])
    result = pvwatts_dc(irradiance, 25, 400, -0.004, k=0)
    np.testing.assert_allclose(result, [0, 40, 80, 200, 400, 480])


def test_cap_without_correction():
    result = pvwatts_dc(1200, 25, 400, -0.004, cap_adjustment=True)
    assert result == pytest.approx(480)


@pytest.mark.parametrize("k", [None, 0, 0.04])
def test_scalar_output(k):
    result = pvwatts_dc(1000, 25, 400, -0.004, k=k)
    assert np.isscalar(result)
    assert result == pytest.approx(400)


@pytest.mark.parametrize("k", [None, 0.04])
def test_nan_propagation(k):
    irradiance = np.array([np.nan, 500, 1000])
    temperatures = np.array([25, np.nan, 25])
    result = pvwatts_dc(irradiance, temperatures, 400, -0.004, k=k)
    np.testing.assert_allclose(result, [np.nan, np.nan, 400], equal_nan=True)
