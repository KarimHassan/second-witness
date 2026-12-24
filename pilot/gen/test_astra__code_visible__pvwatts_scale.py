# generated: astra / code-visible / pvwatts-scale
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


@pytest.mark.parametrize("pdc0", [100.0, 500.0, 1234.5, 10000.0])
def test_standard_test_conditions(pdc0):
    result = pvwatts_dc(1000.0, 25.0, pdc0, -0.004)
    assert result == pytest.approx(pdc0)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0.0, 0.0),
        (50.0, 25.0),
        (100.0, 50.0),
        (200.0, 100.0),
        (500.0, 250.0),
        (800.0, 400.0),
        (1000.0, 500.0),
        (1200.0, 600.0),
        (1500.0, 750.0),
    ],
)
def test_irradiance_scaling(irradiance, expected):
    result = pvwatts_dc(irradiance, 25.0, 500.0, -0.004)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, gamma_pdc, expected",
    [
        (-25.0, -0.004, 600.0),
        (0.0, -0.004, 550.0),
        (25.0, -0.004, 500.0),
        (50.0, -0.004, 450.0),
        (75.0, -0.004, 400.0),
        (50.0, -0.002, 475.0),
        (50.0, -0.005, 437.5),
        (80.0, 0.0, 500.0),
        (50.0, 0.004, 550.0),
    ],
)
def test_temperature_response(temp_cell, gamma_pdc, expected):
    result = pvwatts_dc(1000.0, temp_cell, 500.0, gamma_pdc)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, temp_cell, pdc0, gamma_pdc, temp_ref, expected",
    [
        (800.0, 45.0, 500.0, -0.004, 25.0, 368.0),
        (600.0, 10.0, 400.0, -0.005, 30.0, 264.0),
        (750.0, 40.0, 320.0, -0.003, 40.0, 240.0),
        (1200.0, 50.0, 250.0, -0.004, 0.0, 240.0),
        (1000.0, -10.0, 500.0, -0.004, -20.0, 480.0),
    ],
)
def test_combined_irradiance_and_temperature(
    irradiance, temp_cell, pdc0, gamma_pdc, temp_ref, expected
):
    result = pvwatts_dc(
        irradiance, temp_cell, pdc0, gamma_pdc, temp_ref=temp_ref
    )
    assert result == pytest.approx(expected)


def test_documented_marion_example():
    result = pvwatts_dc(200.0, 25.0, 500.0, -0.004, k=0.01)
    assert result == pytest.approx(95.0)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0.0, 0.0),
        (50.0, 21.58203125),
        (100.0, 45.3125),
        (150.0, 70.01953125),
        (200.0, 95.0),
        (400.0, 196.25),
        (600.0, 297.5),
        (800.0, 398.75),
        (1000.0, 500.0),
        (1200.0, 601.25),
        (1400.0, 702.5),
    ],
)
def test_marion_piecewise_correction(irradiance, expected):
    result = pvwatts_dc(irradiance, 25.0, 500.0, -0.004, k=0.01)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("cap_adjustment", [False, True])
@pytest.mark.parametrize(
    "pdc0, k, expected",
    [
        (500.0, 0.0, 100.0),
        (500.0, 0.02, 90.0),
        (500.0, -0.01, 105.0),
        (1000.0, 0.01, 190.0),
        (350.0, 0.03, 59.5),
    ],
)
def test_marion_coefficient_at_200(pdc0, k, expected, cap_adjustment):
    result = pvwatts_dc(
        200.0, 25.0, pdc0, -0.004, k=k, cap_adjustment=cap_adjustment
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "cap_adjustment, expected",
    [
        (False, [45.3125, 95.0, 297.5, 500.0, 601.25, 803.75]),
        (True, [45.3125, 95.0, 297.5, 500.0, 600.0, 800.0]),
    ],
)
def test_cap_adjustment_only_affects_high_irradiance(
    cap_adjustment, expected
):
    irradiance = np.array([100.0, 200.0, 600.0, 1000.0, 1200.0, 1600.0])
    result = pvwatts_dc(
        irradiance, 25.0, 500.0, -0.004,
        k=0.01, cap_adjustment=cap_adjustment,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "irradiance, temp_cell, temp_ref, expected",
    [
        (100.0, 50.0, 25.0, 40.3125),
        (200.0, 50.0, 25.0, 85.0),
        (600.0, 0.0, 25.0, 327.5),
        (800.0, 55.0, 30.0, 358.75),
        (1000.0, 50.0, 25.0, 450.0),
        (1200.0, 50.0, 25.0, 541.25),
    ],
)
def test_marion_correction_with_temperature(
    irradiance, temp_cell, temp_ref, expected
):
    result = pvwatts_dc(
        irradiance, temp_cell, 500.0, -0.004,
        temp_ref=temp_ref, k=0.01,
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("cap_adjustment", [False, True])
def test_zero_correction_preserves_positive_power(cap_adjustment):
    irradiance = np.array([0.0, 100.0, 200.0, 500.0, 1000.0, 1200.0])
    result = pvwatts_dc(
        irradiance, 50.0, 500.0, -0.004,
        k=0.0, cap_adjustment=cap_adjustment,
    )
    np.testing.assert_allclose(result, [0.0, 45.0, 90.0, 225.0, 450.0, 540.0])


def test_cap_without_correction_has_no_effect():
    result = pvwatts_dc(
        np.array([200.0, 1000.0, 1200.0]),
        25.0, 500.0, -0.004, cap_adjustment=True,
    )
    np.testing.assert_allclose(result, [100.0, 500.0, 600.0])


def test_corrected_negative_power_is_clipped_to_zero():
    irradiance = np.array([0.0, 10.0, 50.0, 100.0, 200.0])
    result = pvwatts_dc(irradiance, 25.0, 500.0, -0.004, k=0.08)
    np.testing.assert_allclose(
        result, [0.0, 0.0, 0.0, 12.5, 60.0], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("k", [None, 0.0, 0.01])
def test_zero_rated_power(k):
    result = pvwatts_dc(
        np.array([0.0, 100.0, 500.0, 1000.0, 1500.0]),
        45.0, 0.0, -0.004, k=k,
    )
    np.testing.assert_array_equal(result, np.zeros(5))


@pytest.mark.parametrize("k", [None, 0.0, 0.01])
def test_zero_irradiance_at_multiple_temperatures(k):
    temperatures = np.array([-20.0, 0.0, 25.0, 50.0, 85.0])
    result = pvwatts_dc(0.0, temperatures, 500.0, -0.004, k=k)
    np.testing.assert_array_equal(result, np.zeros(5))


def test_elementwise_array_evaluation():
    irradiance = np.array([0, 200, 500, 800, 1000, 1200])
    temperatures = np.array([10, 25, 50, 0, 75, 25])
    result = pvwatts_dc(irradiance, temperatures, 500.0, -0.004)
    np.testing.assert_allclose(result, [0.0, 100.0, 225.0, 440.0, 400.0, 600.0])


@pytest.mark.parametrize(
    "k, expected",
    [
        (None, [[110.0, 330.0, 550.0], [90.0, 270.0, 450.0]]),
        (0.01, [[105.0, 327.5, 550.0], [85.0, 267.5, 450.0]]),
    ],
)
def test_numpy_broadcasting(k, expected):
    irradiance = np.array([[200.0, 600.0, 1000.0]])
    temperatures = np.array([[0.0], [50.0]])
    result = pvwatts_dc(irradiance, temperatures, 500.0, -0.004, k=k)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("k", [None, 0.0, 0.01])
def test_scalar_inputs_return_scalar(k):
    result = pvwatts_dc(1000.0, 25.0, 500.0, -0.004, k=k)
    assert np.isscalar(result)
    assert result == pytest.approx(500.0)


@pytest.mark.parametrize("k", [None, 0.01])
def test_nan_propagation(k):
    irradiance = np.array([1000.0, np.nan, 500.0, 0.0])
    temperatures = np.array([25.0, 25.0, np.nan, 25.0])
    result = pvwatts_dc(irradiance, temperatures, 500.0, -0.004, k=k)
    np.testing.assert_allclose(
        result, [500.0, np.nan, np.nan, 0.0], equal_nan=True
    )
