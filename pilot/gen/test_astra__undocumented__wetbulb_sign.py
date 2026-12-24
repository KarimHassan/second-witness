# generated: astra / undocumented / wetbulb-sign
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetHumRatioFromTWetBulb


# Reference saturation vapor pressures in Pa, from the ASHRAE
# saturation pressure correlations over ice and liquid water.
SAT_VAPOR_PRESSURE = {
    -10.0: 259.902865,
    -5.0: 401.764122,
    0.0: 611.153571,
    10.0: 1227.995275,
    20.0: 2338.803700,
    30.0: 4246.030244,
    40.0: 7383.460009,
}


@pytest.mark.parametrize("temperature", SAT_VAPOR_PRESSURE)
@pytest.mark.parametrize("pressure", [80000.0, 101325.0, 110000.0])
def test_equal_bulb_temperatures_give_saturated_humidity_ratio(
    temperature, pressure
):
    vapor_pressure = SAT_VAPOR_PRESSURE[temperature]
    expected = 0.621945 * vapor_pressure / (pressure - vapor_pressure)

    actual = GetHumRatioFromTWetBulb(temperature, temperature, pressure)

    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure",
    [
        (5.0, 0.0, 101325.0),
        (15.0, 10.0, 101325.0),
        (25.0, 20.0, 101325.0),
        (30.0, 20.0, 101325.0),
        (35.0, 30.0, 101325.0),
        (50.0, 40.0, 101325.0),
        (30.0, 20.0, 80000.0),
        (30.0, 20.0, 110000.0),
        (45.0, 30.0, 90000.0),
    ],
)
def test_liquid_water_adiabatic_saturation_energy_balance(
    dry_bulb, wet_bulb, pressure
):
    vapor_pressure = SAT_VAPOR_PRESSURE[wet_bulb]
    saturated_ratio = 0.621945 * vapor_pressure / (pressure - vapor_pressure)

    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)

    # Specific enthalpies in kJ/kg, referenced to liquid water at 0 °C.
    inlet_enthalpy = 1.006 * dry_bulb + actual * (2501.0 + 1.86 * dry_bulb)
    water_enthalpy = 4.186 * wet_bulb
    outlet_enthalpy = (
        1.006 * wet_bulb + saturated_ratio * (2501.0 + 1.86 * wet_bulb)
    )

    np.testing.assert_allclose(
        inlet_enthalpy + (saturated_ratio - actual) * water_enthalpy,
        outlet_enthalpy,
        rtol=1e-7,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure",
    [
        (-9.0, -10.0, 101325.0),
        (-8.0, -10.0, 101325.0),
        (-3.0, -5.0, 101325.0),
        (0.0, -5.0, 101325.0),
        (1.0, -5.0, 80000.0),
        (-7.0, -10.0, 110000.0),
    ],
)
def test_ice_adiabatic_saturation_energy_balance(dry_bulb, wet_bulb, pressure):
    vapor_pressure = SAT_VAPOR_PRESSURE[wet_bulb]
    saturated_ratio = 0.621945 * vapor_pressure / (pressure - vapor_pressure)

    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)

    # Specific enthalpies in kJ/kg, referenced to ice at 0 °C.
    inlet_enthalpy = 1.006 * dry_bulb + actual * (2830.0 + 1.86 * dry_bulb)
    ice_enthalpy = 2.1 * wet_bulb
    outlet_enthalpy = (
        1.006 * wet_bulb + saturated_ratio * (2830.0 + 1.86 * wet_bulb)
    )

    np.testing.assert_allclose(
        inlet_enthalpy + (saturated_ratio - actual) * ice_enthalpy,
        outlet_enthalpy,
        rtol=1e-7,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure",
    [
        (30.0, 0.0, 101325.0),
        (40.0, 10.0, 101325.0),
        (10.0, -10.0, 101325.0),
        (0.0, -20.0, 80000.0),
    ],
)
def test_humidity_ratio_is_clamped_to_minimum(dry_bulb, wet_bulb, pressure):
    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)

    assert actual == pytest.approx(1e-7, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb",
    [
        (20.0, 21.0),
        (0.0, 0.001),
        (-10.0, -9.0),
        (-1.0, 1.0),
    ],
)
def test_wet_bulb_above_dry_bulb_raises_value_error(dry_bulb, wet_bulb):
    with pytest.raises(ValueError):
        GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, 101325.0)
