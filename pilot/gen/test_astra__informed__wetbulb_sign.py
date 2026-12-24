# generated: astra / informed / wetbulb-sign
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetHumRatioFromTWetBulb


# ASHRAE Handbook - Fundamentals (2017), chapter 1.
# Equations 5 and 6 give saturation vapor pressure in Pa.
# The saturation humidity ratio is Ws = 0.621945 * Pws / (P - Pws).
# Equation 33 applies over liquid water and equation 35 over ice.
# All temperatures supplied to the function are in degrees Celsius.


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure, expected",
    [
        (
            30.0,
            20.0,
            101325.0,
            # Pws(20) = 2338.803700074 Pa
            # Ws = 0.621945 * 2338.803700074 / (101325 - 2338.803700074)
            # W = ((2501 - 2.326*20)*Ws - 1.006*(30-20))
            #     / (2501 + 1.86*30 - 4.186*20)
            (2454.48 * (0.621945 * 2338.803700074 / 98986.196299926) - 10.06)
            / 2473.08,
        ),
        (
            25.0,
            20.0,
            101325.0,
            # Pws(20) = 2338.803700074 Pa
            # Ws = 0.621945 * 2338.803700074 / (101325 - 2338.803700074)
            # W = ((2501 - 2.326*20)*Ws - 1.006*(25-20))
            #     / (2501 + 1.86*25 - 4.186*20)
            (2454.48 * (0.621945 * 2338.803700074 / 98986.196299926) - 5.03)
            / 2463.78,
        ),
        (
            30.0,
            20.0,
            80000.0,
            # Pws(20) = 2338.803700074 Pa
            # Ws = 0.621945 * 2338.803700074 / (80000 - 2338.803700074)
            # W = ((2501 - 2.326*20)*Ws - 1.006*(30-20))
            #     / (2501 + 1.86*30 - 4.186*20)
            (2454.48 * (0.621945 * 2338.803700074 / 77661.196299926) - 10.06)
            / 2473.08,
        ),
        (
            15.0,
            10.0,
            101325.0,
            # Pws(10) = 1227.995275441 Pa
            # Ws = 0.621945 * 1227.995275441 / (101325 - 1227.995275441)
            # W = ((2501 - 2.326*10)*Ws - 1.006*(15-10))
            #     / (2501 + 1.86*15 - 4.186*10)
            (2477.74 * (0.621945 * 1227.995275441 / 100097.004724559) - 5.03)
            / 2487.04,
        ),
    ],
)
def test_humidity_ratio_above_freezing(dry_bulb, wet_bulb, pressure, expected):
    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure, expected",
    [
        (
            0.0,
            -5.0,
            101325.0,
            # Pws(-5) = 401.764122479 Pa
            # Ws = 0.621945 * 401.764122479 / (101325 - 401.764122479)
            # W = ((2830 - 0.24*(-5))*Ws - 1.006*(0-(-5)))
            #     / (2830 + 1.86*0 - 2.1*(-5))
            (2831.2 * (0.621945 * 401.764122479 / 100923.235877521) - 5.03)
            / 2840.5,
        ),
        (
            -8.0,
            -10.0,
            101325.0,
            # Pws(-10) = 259.902864952 Pa
            # Ws = 0.621945 * 259.902864952 / (101325 - 259.902864952)
            # W = ((2830 - 0.24*(-10))*Ws - 1.006*(-8-(-10)))
            #     / (2830 + 1.86*(-8) - 2.1*(-10))
            (2832.4 * (0.621945 * 259.902864952 / 101065.097135048) - 2.012)
            / 2836.12,
        ),
        (
            1.0,
            -5.0,
            80000.0,
            # Pws(-5) = 401.764122479 Pa
            # Ws = 0.621945 * 401.764122479 / (80000 - 401.764122479)
            # W = ((2830 - 0.24*(-5))*Ws - 1.006*(1-(-5)))
            #     / (2830 + 1.86*1 - 2.1*(-5))
            (2831.2 * (0.621945 * 401.764122479 / 79598.235877521) - 6.036)
            / 2842.36,
        ),
    ],
)
def test_humidity_ratio_below_freezing(dry_bulb, wet_bulb, pressure, expected):
    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


def test_humidity_ratio_at_freezing_uses_liquid_water_equation():
    # Pws(0) = 611.153570891 Pa from the ice saturation pressure equation.
    # Ws = 0.621945 * 611.153570891 / (101325 - 611.153570891)
    # Equation 33 applies at TWetBulb = 0 degrees Celsius.
    # W = ((2501 - 2.326*0)*Ws - 1.006*(5-0))
    #     / (2501 + 1.86*5 - 4.186*0)
    expected = (
        2501.0 * (0.621945 * 611.153570891 / 100713.846429109) - 5.03
    ) / 2510.3
    actual = GetHumRatioFromTWetBulb(5.0, 0.0, 101325.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "temperature, pressure, expected",
    [
        (
            25.0,
            101325.0,
            # At saturation, TDryBulb = TWetBulb and equation 33 reduces to Ws.
            # W = 0.621945 * 3169.216470144 / (101325 - 3169.216470144)
            0.621945 * 3169.216470144 / 98155.783529856,
        ),
        (
            20.0,
            80000.0,
            # At saturation, equation 33 reduces to Ws.
            # W = 0.621945 * 2338.803700074 / (80000 - 2338.803700074)
            0.621945 * 2338.803700074 / 77661.196299926,
        ),
        (
            0.0,
            101325.0,
            # At saturation, equation 33 reduces to Ws.
            # W = 0.621945 * 611.153570891 / (101325 - 611.153570891)
            0.621945 * 611.153570891 / 100713.846429109,
        ),
        (
            -10.0,
            101325.0,
            # At saturation, equation 35 reduces to Ws.
            # W = 0.621945 * 259.902864952 / (101325 - 259.902864952)
            0.621945 * 259.902864952 / 101065.097135048,
        ),
    ],
)
def test_equal_bulb_temperatures_return_saturation_ratio(
    temperature, pressure, expected
):
    actual = GetHumRatioFromTWetBulb(temperature, temperature, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb, pressure, expected",
    [
        (
            40.0,
            10.0,
            101325.0,
            # Ws = 0.621945 * 1227.995275441 / (101325 - 1227.995275441)
            # W = (2477.74*Ws - 1.006*30) / (2501 + 1.86*40 - 4.186*10)
            # W < 0, so max(W, 1e-7) = 1e-7.
            1e-7,
        ),
        (
            0.0,
            -10.0,
            101325.0,
            # Ws = 0.621945 * 259.902864952 / (101325 - 259.902864952)
            # W = (2832.4*Ws - 1.006*10) / (2830 + 1.86*0 - 2.1*(-10))
            # W < 0, so max(W, 1e-7) = 1e-7.
            1e-7,
        ),
    ],
)
def test_negative_calculated_ratio_returns_minimum(
    dry_bulb, wet_bulb, pressure, expected
):
    actual = GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, pressure)
    assert actual == expected


@pytest.mark.parametrize(
    "dry_bulb, wet_bulb",
    [
        (20.0, 21.0),
        (0.0, 0.01),
        (-10.0, -9.0),
        (-1.0, 1.0),
    ],
)
def test_wet_bulb_above_dry_bulb_raises_value_error(dry_bulb, wet_bulb):
    with pytest.raises(ValueError):
        GetHumRatioFromTWetBulb(dry_bulb, wet_bulb, 101325.0)
