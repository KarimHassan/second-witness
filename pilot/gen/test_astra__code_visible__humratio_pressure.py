# generated: astra / code-visible / humratio-pressure
import numpy as np
import pytest
import psychrolib
from psychrolib import GetHumRatioFromVapPres

psychrolib.SetUnitSystem(psychrolib.SI)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (1325.0, 101325.0, 0.00824077125),
        (2000.0, 100000.0, 0.012692755102040816),
        (1000.0, 101000.0, 0.00621945),
        (2500.0, 102500.0, 0.015548625),
        (5000.0, 55000.0, 0.0621945),
        (10000.0, 30000.0, 0.3109725),
        (50000.0, 100000.0, 0.621945),
        (90000.0, 100000.0, 5.597505),
        (99000.0, 100000.0, 61.572555),
    ],
)
def test_humidity_ratio_reference_values(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("pressure", [60000.0, 80000.0, 101325.0, 120000.0])
@pytest.mark.parametrize("vap_pres", [0.1, 100.0, 611.21, 1500.0, 3169.8, 10000.0])
def test_humidity_ratio_ashrae_equation_20(vap_pres, pressure):
    dry_air_pressure = pressure - vap_pres
    expected = 0.621945 * vap_pres / dry_air_pressure
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("pressure", [60000.0, 101325.0, 120000.0])
@pytest.mark.parametrize("vap_pres", [0.0, 1e-10, 1e-6, 0.001])
def test_minimum_humidity_ratio(vap_pres, pressure):
    assert GetHumRatioFromVapPres(vap_pres, pressure) == 1e-7


@pytest.mark.parametrize("pressure", [60000.0, 101325.0, 120000.0])
@pytest.mark.parametrize("factor", [0.999999, 1.0, 1.000001, 2.0])
def test_minimum_humidity_ratio_boundary(pressure, factor):
    minimum = 1e-7
    vap_pres = factor * pressure * minimum / (0.621945 + minimum)
    expected = max(minimum, 0.621945 * vap_pres / (pressure - vap_pres))
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("vap_pres", [-1e-12, -0.01, -1.0, -1000.0])
def test_negative_vapor_pressure_raises_value_error(vap_pres):
    with pytest.raises(ValueError):
        GetHumRatioFromVapPres(vap_pres, 101325.0)


@pytest.mark.parametrize("dry_air_pressure", [1000.0, 100.0, 1.0, 0.125])
def test_humidity_ratio_near_total_pressure(dry_air_pressure):
    pressure = 101325.0
    vap_pres = pressure - dry_air_pressure
    expected = 0.621945 * vap_pres / dry_air_pressure
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [1e-6, 0.001, 0.01, 0.025, 0.1, 1.0, 10.0])
@pytest.mark.parametrize("pressure", [70000.0, 101325.0, 125000.0])
def test_humidity_ratio_from_independently_derived_vapor_pressure(
    humidity_ratio, pressure
):
    vap_pres = pressure * humidity_ratio / (0.621945 + humidity_ratio)
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, humidity_ratio, rtol=1e-12, atol=0.0)
