# generated: astra / undocumented / humratio-pressure
import numpy as np
import pytest
import psychrolib
from psychrolib import GetHumRatioFromVapPres

psychrolib.SetUnitSystem(psychrolib.SI)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (1000.0, 100000.0, 0.006282272727272727),
        (2000.0, 100000.0, 0.012692755102040816),
        (10000.0, 100000.0, 0.069105),
        (20000.0, 100000.0, 0.15548625),
        (50000.0, 100000.0, 0.621945),
        (75000.0, 100000.0, 1.865835),
        (90000.0, 100000.0, 5.597505),
        (1000.0, 80000.0, 0.007872721518987342),
    ],
)
def test_known_humidity_ratios(vap_pres, pressure, expected):
    result = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("pressure", [60000.0, 80000.0, 101325.0, 120000.0])
@pytest.mark.parametrize("vap_pres", [0.1, 100.0, 611.657, 1500.0, 3500.0, 10000.0])
def test_humidity_ratio_from_partial_pressures(vap_pres, pressure):
    dry_air_pressure = pressure - vap_pres
    expected = 0.621945 * vap_pres / dry_air_pressure
    result = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("pressure", [60000.0, 101325.0, 120000.0])
@pytest.mark.parametrize("vap_pres", [0.0, 1e-12, 1e-6, 0.001])
def test_minimum_humidity_ratio(vap_pres, pressure):
    assert GetHumRatioFromVapPres(vap_pres, pressure) == 1e-7


@pytest.mark.parametrize("pressure", [80000.0, 101325.0])
@pytest.mark.parametrize("ratio", [0.5e-7, 1e-7, 1.0001e-7, 2e-7, 1e-5, 0.01, 0.1, 1.0])
def test_inverse_humidity_ratio_relation(pressure, ratio):
    vap_pres = pressure * ratio / (0.621945 + ratio)
    result = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(result, max(ratio, 1e-7), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("vap_pres", [-1e-12, -0.01, -1.0, -1000.0])
def test_negative_vapor_pressure_raises_value_error(vap_pres):
    with pytest.raises(ValueError):
        GetHumRatioFromVapPres(vap_pres, 101325.0)
