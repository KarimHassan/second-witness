# generated: astra / code-visible / pvwatts-gamma
import numpy as np
import pytest

from pvlib.pvsystem import pvwatts_dc


@pytest.mark.parametrize("pdc0", [100.0, 500.0, 1250.0])
@pytest.mark.parametrize("gamma_pdc", [-0.002, -0.004, -0.005])
def test_standard_test_conditions(pdc0, gamma_pdc):
    actual = pvwatts_dc(1000.0, 25.0, pdc0, gamma_pdc)
    assert actual == pytest.approx(pdc0)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0.0, 0.0),
        (50.0, 25.0),
        (200.0, 100.0),
        (500.0, 250.0),
        (800.0, 400.0),
        (1000.0, 500.0),
        (1200.0, 600.0),
    ],
)
def test_irradiance_scaling_at_reference_temperature(irradiance, expected):
    actual = pvwatts_dc(irradiance, 25.0, 500.0, -0.004)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, expected",
    [
        (-25.0, 600.0),
        (0.0, 550.0),
        (15.0, 520.0),
        (25.0, 500.0),
        (35.0, 480.0),
        (50.0, 450.0),
        (75.0, 400.0),
    ],
)
def test_temperature_dependence(temp_cell, expected):
    actual = pvwatts_dc(1000.0, temp_cell, 500.0, -0.004)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "temp_cell, temp_ref, expected",
    [
        (20.0, 20.0, 400.0),
        (40.0, 20.0, 368.0),
        (20.0, 40.0, 432.0),
        (-10.0, -10.0, 400.0),
        (0.0, -10.0, 384.0),
        (30.0, 0.0, 352.0),
    ],
)
def test_custom_reference_temperature(temp_cell, temp_ref, expected):
    actual = pvwatts_dc(
        800.0, temp_cell, 500.0, -0.004, temp_ref=temp_ref
    )
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "gamma_pdc, expected",
    [
        (-0.005, 350.0),
        (-0.002, 380.0),
        (0.0, 400.0),
        (0.002, 420.0),
    ],
)
def test_temperature_coefficient(gamma_pdc, expected):
    actual = pvwatts_dc(800.0, 50.0, 500.0, gamma_pdc)
    assert actual == pytest.approx(expected)


def test_temperature_offset_invariance():
    original = pvwatts_dc(750.0, 45.0, 400.0, -0.005, temp_ref=25.0)
    shifted = pvwatts_dc(750.0, 65.0, 400.0, -0.005, temp_ref=45.0)
    assert original == pytest.approx(270.0)
    assert shifted == pytest.approx(original)


@pytest.mark.parametrize("k", [None, 0.0, 0.01])
@pytest.mark.parametrize("cap_adjustment", [False, True])
def test_zero_irradiance(k, cap_adjustment):
    actual = pvwatts_dc(
        0.0, 45.0, 500.0, -0.004, k=k, cap_adjustment=cap_adjustment
    )
    assert actual == pytest.approx(0.0)


@pytest.mark.parametrize(
    "pdc0, k, expected",
    [
        (500.0, 0.01, 95.0),
        (500.0, 0.02, 90.0),
        (400.0, 0.01, 76.0),
        (500.0, 0.0, 100.0),
        (500.0, -0.01, 105.0),
    ],
)
def test_irradiance_correction_definition_at_200(pdc0, k, expected):
    actual = pvwatts_dc(200.0, 25.0, pdc0, -0.004, k=k)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "irradiance, expected",
    [
        (0.0, 0.0),
        (50.0, 21.58203125),
        (100.0, 45.3125),
        (150.0, 70.01953125),
        (199.0, 94.500000003125),
        (200.0, 95.0),
        (201.0, 95.50625),
        (400.0, 196.25),
        (600.0, 297.5),
        (800.0, 398.75),
        (999.0, 499.49375),
        (1000.0, 500.0),
        (1001.0, 500.50625),
        (1200.0, 601.25),
    ],
)
def test_piecewise_irradiance_correction(irradiance, expected):
    actual = pvwatts_dc(irradiance, 25.0, 500.0, 0.0, k=0.01)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "cap_adjustment, expected",
    [
        (False, [45.3125, 95.0, 297.5, 500.0, 601.25, 702.5]),
        (True, [45.3125, 95.0, 297.5, 500.0, 600.0, 700.0]),
    ],
)
def test_cap_adjustment(cap_adjustment, expected):
    irradiance = np.array([100.0, 200.0, 600.0, 1000.0, 1200.0, 1400.0])
    actual = pvwatts_dc(
        irradiance, 25.0, 500.0, 0.0, k=0.01,
        cap_adjustment=cap_adjustment,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "irradiance, temp_cell, expected",
    [
        (100.0, 50.0, 40.3125),
        (200.0, 50.0, 85.0),
        (600.0, 50.0, 267.5),
        (600.0, 0.0, 327.5),
        (1000.0, 50.0, 450.0),
        (1200.0, 50.0, 541.25),
    ],
)
def test_combined_temperature_and_irradiance_correction(
    irradiance, temp_cell, expected
):
    actual = pvwatts_dc(irradiance, temp_cell, 500.0, -0.004, k=0.01)
    assert actual == pytest.approx(expected)


def test_capped_adjustment_preserves_temperature_effect_above_1000():
    actual = pvwatts_dc(
        1200.0, 50.0, 500.0, -0.004, k=0.01, cap_adjustment=True
    )
    assert actual == pytest.approx(540.0)


def test_correction_clips_negative_power_to_zero():
    irradiance = np.array([0.0, 10.0, 50.0, 100.0, 200.0])
    actual = pvwatts_dc(irradiance, 25.0, 500.0, 0.0, k=0.1)
    expected = np.array([0.0, 0.0, 0.0, 3.125, 50.0])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_zero_correction_matches_unadjusted_power():
    irradiance = np.array([0.0, 100.0, 200.0, 500.0, 1000.0, 1200.0])
    temp_cell = np.array([15.0, 25.0, 35.0, 45.0, 50.0, 0.0])
    expected = np.array([0.0, 50.0, 96.0, 230.0, 450.0, 660.0])
    unadjusted = pvwatts_dc(irradiance, temp_cell, 500.0, -0.004)
    adjusted = pvwatts_dc(irradiance, temp_cell, 500.0, -0.004, k=0.0)
    np.testing.assert_allclose(unadjusted, expected)
    np.testing.assert_allclose(adjusted, expected)


def test_numpy_broadcasting():
    irradiance = np.array([[200.0], [800.0], [1000.0]])
    temp_cell = np.array([0.0, 25.0, 50.0])
    expected = np.array([
        [110.0, 100.0, 90.0],
        [440.0, 400.0, 360.0],
        [550.0, 500.0, 450.0],
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500.0, -0.004)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected)


def test_numpy_broadcasting_with_correction():
    irradiance = np.array([[100.0], [600.0], [1200.0]])
    temp_cell = np.array([0.0, 25.0, 50.0])
    expected = np.array([
        [50.3125, 45.3125, 40.3125],
        [327.5, 297.5, 267.5],
        [661.25, 601.25, 541.25],
    ])
    actual = pvwatts_dc(irradiance, temp_cell, 500.0, -0.004, k=0.01)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("k", [None, 0.0, 0.01])
def test_nan_propagation(k):
    irradiance = np.array([np.nan, 500.0, 1000.0])
    temp_cell = np.array([25.0, np.nan, 25.0])
    actual = pvwatts_dc(irradiance, temp_cell, 500.0, -0.004, k=k)
    expected = np.array([np.nan, np.nan, 500.0])
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("k", [None, 0.0, 0.01])
def test_scalar_inputs_return_scalar_power(k):
    actual = pvwatts_dc(1000.0, 25.0, 500.0, -0.004, k=k)
    assert np.isscalar(actual)
    assert actual == pytest.approx(500.0)
