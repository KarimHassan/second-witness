# generated: astra / code-visible / wetbulb-sign
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetHumRatioFromTWetBulb


@pytest.mark.parametrize(
    "temperature, saturation_pressure",
    [
        (-20.0, 103.2604),
        (-10.0, 259.9029),
        (-5.0, 401.7641),
        (0.0, 611.1536),
        (10.0, 1227.9953),
        (20.0, 2338.8037),
        (30.0, 4246.0302),
        (40.0, 7383.4600),
    ],
)
@pytest.mark.parametrize("pressure", [80000.0, 101325.0, 110000.0])
def test_equal_bulb_temperatures_give_saturated_humidity_ratio(
    temperature, saturation_pressure, pressure
):
    expected = 0.621945 * saturation_pressure / (pressure - saturation_pressure)
    actual = GetHumRatioFromTWetBulb(temperature, temperature, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure, saturation_pressure",
    [
        (15.0, 10.0, 101325.0, 1227.9953),
        (25.0, 20.0, 101325.0, 2338.8037),
        (30.0, 20.0, 80000.0, 2338.8037),
        (35.0, 30.0, 101325.0, 4246.0302),
        (45.0, 40.0, 95000.0, 7383.4600),
        (50.0, 30.0, 110000.0, 4246.0302),
    ],
)
def test_above_freezing_satisfies_adiabatic_saturation_energy_balance(
    dry_bulb, wet_bulb, pressure, saturation_pressure
):
    saturated_ratio = (
        0.621945 * saturation_pressure / (pressure - saturation_pressure)
    )
    humidity_ratio = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)

    inlet_enthalpy = 1.006 * dry_bulb + humidity_ratio * (2501.0 + 1.86 * dry_bulb)
    liquid_water_enthalpy = 4.186 * wet_bulb
    added_water_enthalpy = (saturated_ratio - humidity_ratio) * liquid_water_enthalpy
    outlet_enthalpy = (
        1.006 * wet_bulb + saturated_ratio * (2501.0 + 1.86 * wet_bulb)
    )

    np.testing.assert_allclose(
        inlet_enthalpy + added_water_enthalpy,
        outlet_enthalpy,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure, saturation_pressure",
    [
        (-19.0, -20.0, 101325.0, 103.2604),
        (-8.0, -10.0, 101325.0, 259.9029),
        (-7.0, -10.0, 80000.0, 259.9029),
        (-2.0, -5.0, 101325.0, 401.7641),
        (0.0, -5.0, 95000.0, 401.7641),
        (1.0, -5.0, 80000.0, 401.7641),
    ],
)
def test_below_freezing_satisfies_ice_saturation_energy_balance(
    dry_bulb, wet_bulb, pressure, saturation_pressure
):
    saturated_ratio = (
        0.621945 * saturation_pressure / (pressure - saturation_pressure)
    )
    humidity_ratio = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)

    inlet_enthalpy = 1.006 * dry_bulb + humidity_ratio * (2501.0 + 1.86 * dry_bulb)
    ice_enthalpy = -329.0 + 2.1 * wet_bulb
    added_ice_enthalpy = (saturated_ratio - humidity_ratio) * ice_enthalpy
    outlet_enthalpy = (
        1.006 * wet_bulb + saturated_ratio * (2501.0 + 1.86 * wet_bulb)
    )

    np.testing.assert_allclose(
        inlet_enthalpy + added_ice_enthalpy,
        outlet_enthalpy,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("dry_bulb", [1.0, 5.0, 8.0])
def test_zero_wet_bulb_uses_liquid_water_equation(dry_bulb):
    pressure = 101325.0
    saturation_pressure = 611.1536
    saturated_ratio = (
        0.621945 * saturation_pressure / (pressure - saturation_pressure)
    )
    expected = (2501.0 * saturated_ratio - 1.006 * dry_bulb) / (
        2501.0 + 1.86 * dry_bulb
    )
    actual = GetHumRatioFromTWetBulb(dry_bulb, 0.0, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure",
    [
        (30.0, 0.0, 101325.0),
        (40.0, 10.0, 101325.0),
        (10.0, -10.0, 101325.0),
        (-5.0, -20.0, 80000.0),
    ],
)
def test_negative_calculated_humidity_ratio_is_clamped_to_minimum(
    dry_bulb, wet_bulb, pressure
):
    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)
    assert actual == pytest.approx(1e-7, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb",
    [
        (20.0, 21.0),
        (0.0, 0.01),
        (-10.0, -9.0),
        (-1.0, 1.0),
        (25.0, 25.000001),
    ],
)
def test_wet_bulb_above_dry_bulb_raises_value_error(dry_bulb, wet_bulb):
    with pytest.raises(ValueError):
        GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, 101325.0)
