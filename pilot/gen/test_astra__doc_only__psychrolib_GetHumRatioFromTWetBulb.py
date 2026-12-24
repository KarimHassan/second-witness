# generated: astra / doc-only / psychrolib.GetHumRatioFromTWetBulb
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetHumRatioFromTWetBulb


def _saturation_pressure(t_wet):
    """ASHRAE Fundamentals (2017), ch. 1, equations 5 and 6, in Pa."""
    t = t_wet + 273.15

    if t_wet <= 0.01:
        # Equation 5: saturation vapor pressure over ice.
        ln_p = (
            -5.6745359e3 / t
            + 6.3925247
            - 9.677843e-3 * t
            + 6.2215701e-7 * t**2
            + 2.0747825e-9 * t**3
            - 9.484024e-13 * t**4
            + 4.1635019 * np.log(t)
        )
    else:
        # Equation 6: saturation vapor pressure over liquid water.
        ln_p = (
            -5.8002206e3 / t
            + 1.3914993
            - 4.8640239e-2 * t
            + 4.1764768e-5 * t**2
            - 1.4452093e-8 * t**3
            + 6.5459673 * np.log(t)
        )

    return np.exp(ln_p)


def _saturation_humidity_ratio(t_wet, pressure):
    """ASHRAE Fundamentals (2017), ch. 1, equation 23."""
    p_ws = _saturation_pressure(t_wet)
    # W_s = 0.621945 * p_ws / (P - p_ws).
    return 0.621945 * p_ws / (pressure - p_ws)


def test_standard_atmosphere_above_freezing():
    ws = _saturation_humidity_ratio(20.0, 101325.0)
    # Eq. 33: [(2501 - 2.326*20)*Ws - 1.006*(25-20)] / [2501 + 1.86*25 - 4.186*20].
    expected = (2454.48 * ws - 5.03) / 2463.78
    actual = GetHumRatioFromTWetBulb(25.0, 20.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_hot_air_above_freezing():
    ws = _saturation_humidity_ratio(30.0, 101325.0)
    # Eq. 33: [(2501 - 2.326*30)*Ws - 1.006*(40-30)] / [2501 + 1.86*40 - 4.186*30].
    expected = (2431.22 * ws - 10.06) / 2449.82
    actual = GetHumRatioFromTWetBulb(40.0, 30.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_large_wet_bulb_depression():
    ws = _saturation_humidity_ratio(15.0, 101325.0)
    # Eq. 33: [(2501 - 2.326*15)*Ws - 1.006*(35-15)] / [2501 + 1.86*35 - 4.186*15].
    expected = (2466.11 * ws - 20.12) / 2503.31
    actual = GetHumRatioFromTWetBulb(35.0, 15.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("pressure", [70000.0, 85000.0, 101325.0, 110000.0])
def test_pressure_dependence_above_freezing(pressure):
    ws = _saturation_humidity_ratio(18.0, pressure)
    # Eq. 33: [(2501 - 2.326*18)*Ws - 1.006*(28-18)] / [2501 + 1.86*28 - 4.186*18].
    expected = (2459.132 * ws - 10.06) / 2477.732
    actual = GetHumRatioFromTWetBulb(28.0, 18.0, pressure)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_both_temperatures_below_freezing():
    ws = _saturation_humidity_ratio(-10.0, 101325.0)
    # Eq. 35: [(2830 - 0.24*(-10))*Ws - 1.006*(-7+10)] / [2830 + 1.86*(-7) - 2.1*(-10)].
    expected = (2832.4 * ws - 3.018) / 2837.98
    actual = GetHumRatioFromTWetBulb(-7.0, -10.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_very_cold_air():
    ws = _saturation_humidity_ratio(-20.0, 101325.0)
    # Eq. 35: [(2830 - 0.24*(-20))*Ws - 1.006*(-19+20)] / [2830 + 1.86*(-19) - 2.1*(-20)].
    expected = (2834.8 * ws - 1.006) / 2836.66
    actual = GetHumRatioFromTWetBulb(-19.0, -20.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_positive_dry_bulb_negative_wet_bulb():
    ws = _saturation_humidity_ratio(-2.0, 101325.0)
    # Eq. 35: [(2830 - 0.24*(-2))*Ws - 1.006*(3+2)] / [2830 + 1.86*3 - 2.1*(-2)].
    expected = (2830.48 * ws - 5.03) / 2839.78
    actual = GetHumRatioFromTWetBulb(3.0, -2.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("pressure", [65000.0, 80000.0, 101325.0, 105000.0])
def test_pressure_dependence_below_freezing(pressure):
    ws = _saturation_humidity_ratio(-5.0, pressure)
    # Eq. 35: [(2830 - 0.24*(-5))*Ws - 1.006*(-2+5)] / [2830 + 1.86*(-2) - 2.1*(-5)].
    expected = (2831.2 * ws - 3.018) / 2836.78
    actual = GetHumRatioFromTWetBulb(-2.0, -5.0, pressure)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_wet_bulb_exactly_at_freezing():
    ws = _saturation_humidity_ratio(0.0, 101325.0)
    # Eq. 33 at 0 C: [(2501 - 2.326*0)*Ws - 1.006*(5-0)] / [2501 + 1.86*5 - 4.186*0].
    expected = (2501.0 * ws - 5.03) / 2510.3
    actual = GetHumRatioFromTWetBulb(5.0, 0.0, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_wet_bulb_just_below_freezing():
    ws = _saturation_humidity_ratio(-0.001, 101325.0)
    # Eq. 35: [(2830 - 0.24*(-0.001))*Ws - 1.006*(5+0.001)] / [2830 + 1.86*5 + 2.1*0.001].
    expected = (2830.00024 * ws - 5.031006) / 2839.3021
    actual = GetHumRatioFromTWetBulb(5.0, -0.001, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_wet_bulb_just_above_freezing():
    ws = _saturation_humidity_ratio(0.001, 101325.0)
    # Eq. 33: [(2501 - 2.326*0.001)*Ws - 1.006*(5-0.001)] / [2501 + 1.86*5 - 4.186*0.001].
    expected = (2500.997674 * ws - 5.028994) / 2510.295814
    actual = GetHumRatioFromTWetBulb(5.0, 0.001, 101325.0)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize(
    "temperature,pressure",
    [
        (-30.0, 101325.0),
        (-10.0, 85000.0),
        (-0.01, 101325.0),
        (0.0, 101325.0),
        (0.01, 101325.0),
        (10.0, 70000.0),
        (25.0, 101325.0),
        (40.0, 95000.0),
        (60.0, 101325.0),
    ],
)
def test_saturated_air(temperature, pressure):
    p_ws = _saturation_pressure(temperature)
    # Tdry = Twet = T, so the sensible heat term is zero.
    # Eq. 33: (2501 - 2.326*T)*Ws / (2501 + (1.86-4.186)*T) = Ws.
    # Eq. 35: (2830 - 0.24*T)*Ws / (2830 + (1.86-2.1)*T) = Ws.
    # Eq. 23: Ws = 0.621945*p_ws / (P-p_ws).
    expected = 0.621945 * p_ws / (pressure - p_ws)
    actual = GetHumRatioFromTWetBulb(temperature, temperature, pressure)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)
