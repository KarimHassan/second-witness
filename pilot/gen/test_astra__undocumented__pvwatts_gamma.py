# generated: astra / undocumented / pvwatts-gamma
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


def test_standard_test_conditions():
    result = pvwatts_dc(1000, 25, 400, -0.004)
    assert result == pytest.approx(400.0)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0, 0.0),
        (100, 40.0),
        (200, 80.0),
        (500, 200.0),
        (800, 320.0),
        (1000, 400.0),
        (1200, 480.0),
    ],
)
def test_irradiance_scaling_at_reference_temperature(irradiance, expected):
    result = pvwatts_dc(irradiance, 25, 400, -0.004)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, expected",
    [
        (-25, 480.0),
        (0, 440.0),
        (15, 416.0),
        (25, 400.0),
        (35, 384.0),
        (50, 360.0),
        (75, 320.0),
    ],
)
def test_temperature_dependence(temp_cell, expected):
    result = pvwatts_dc(1000, temp_cell, 400, -0.004)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, temp_ref, expected",
    [
        (20, 20, 400.0),
        (30, 20, 384.0),
        (10, 20, 416.0),
        (45, 45, 400.0),
        (25, 45, 432.0),
        (-10, -10, 400.0),
    ],
)
def test_custom_reference_temperature(temp_cell, temp_ref, expected):
    result = pvwatts_dc(1000, temp_cell, 400, -0.004, temp_ref=temp_ref)
    assert result == pytest.approx(expected)


def test_combined_irradiance_and_temperature():
    result = pvwatts_dc(800, 50, 400, -0.004)
    assert result == pytest.approx(288.0)


def test_zero_temperature_coefficient():
    temperatures = np.array([-40.0, 0.0, 25.0, 75.0, 100.0])
    result = pvwatts_dc(750, temperatures, 400, 0.0)
    np.testing.assert_allclose(result, np.full(5, 300.0))


def test_positive_temperature_coefficient():
    result = pvwatts_dc(1000, 45, 400, 0.005)
    assert result == pytest.approx(440.0)


def test_zero_rated_power():
    result = pvwatts_dc(1000, 45, 0, -0.004)
    assert result == pytest.approx(0.0)


def test_array_inputs():
    irradiance = np.array([0.0, 250.0, 500.0, 800.0, 1000.0, 1200.0])
    temperatures = np.array([10.0, 0.0, 25.0, 50.0, 75.0, 15.0])
    expected = np.array([0.0, 110.0, 200.0, 288.0, 320.0, 499.2])
    result = pvwatts_dc(irradiance, temperatures, 400, -0.004)
    np.testing.assert_allclose(result, expected)


def test_numpy_broadcasting():
    irradiance = np.array([[500.0], [1000.0]])
    temperatures = np.array([0.0, 25.0, 50.0])
    expected = np.array([[220.0, 200.0, 180.0], [440.0, 400.0, 360.0]])
    result = pvwatts_dc(irradiance, temperatures, 400, -0.004)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0, 0.0),
        (50, 22.65625),
        (100, 62.5),
        (150, 110.15625),
        (200, 160.0),
        (400, 370.0),
        (600, 580.0),
        (800, 790.0),
        (1000, 1000.0),
        (1200, 1210.0),
    ],
)
def test_marion_correction(irradiance, expected):
    result = pvwatts_dc(irradiance, 25, 1000, 0.0, k=0.04)
    assert result == pytest.approx(expected)


def test_marion_correction_with_temperature_dependence():
    result = pvwatts_dc(600, 50, 1000, -0.004, k=0.04)
    assert result == pytest.approx(520.0)


def test_marion_correction_scales_with_rated_power():
    result = pvwatts_dc(600, 25, 400, 0.0, k=0.04)
    assert result == pytest.approx(232.0)


def test_marion_correction_clips_negative_power():
    irradiance = np.array([0.0, 10.0, 50.0, 100.0, 200.0])
    result = pvwatts_dc(irradiance, 25, 1000, 0.0, k=0.1)
    expected = np.array([0.0, 0.0, 0.0, 6.25, 100.0])
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "cap_adjustment, expected",
    [
        (False, [160.0, 580.0, 1000.0, 1210.0, 1420.0]),
        (True, [160.0, 580.0, 1000.0, 1200.0, 1400.0]),
    ],
)
def test_marion_cap_adjustment(cap_adjustment, expected):
    irradiance = np.array([200.0, 600.0, 1000.0, 1200.0, 1400.0])
    result = pvwatts_dc(
        irradiance, 25, 1000, 0.0, k=0.04, cap_adjustment=cap_adjustment
    )
    np.testing.assert_allclose(result, expected)


def test_zero_marion_coefficient():
    irradiance = np.array([0.0, 100.0, 200.0, 600.0, 1000.0, 1200.0])
    result = pvwatts_dc(irradiance, 25, 1000, -0.004, k=0.0)
    np.testing.assert_allclose(result, irradiance)


def test_cap_adjustment_without_marion_coefficient():
    result = pvwatts_dc(1200, 25, 400, -0.004, cap_adjustment=True)
    assert result == pytest.approx(480.0)


def test_marion_scalar_output():
    result = pvwatts_dc(600.0, 25.0, 1000.0, 0.0, k=0.04)
    assert isinstance(result, float)
    assert result == pytest.approx(580.0)


@pytest.mark.parametrize("k", [None, 0.04])
def test_nan_propagation(k):
    irradiance = np.array([np.nan, 500.0, 1000.0])
    temperatures = np.array([25.0, np.nan, 25.0])
    result = pvwatts_dc(irradiance, temperatures, 400, -0.004, k=k)
    np.testing.assert_allclose(result, [np.nan, np.nan, 400.0], equal_nan=True)
