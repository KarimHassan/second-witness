# generated: astra / informed / humratio-pressure
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetHumRatioFromVapPres


# ASHRAE Fundamentals (2017), ch. 1, eq. 20:
# W = 0.621945 * p_w / (p - p_w), where p - p_w is dry-air pressure.
@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (1000.0, 101000.0, 0.00621945),  # 0.621945 * 1000 / (101000 - 1000)
        (1325.0, 101325.0, 0.00824077125),  # 0.621945 * 1325 / (101325 - 1325)
        (2000.0, 102000.0, 0.0124389),  # 0.621945 * 2000 / (102000 - 2000)
        (2500.0, 102500.0, 0.015548625),  # 0.621945 * 2500 / (102500 - 2500)
        (4000.0, 84000.0, 0.03109725),  # 0.621945 * 4000 / (84000 - 4000)
        (10000.0, 100000.0, 0.069105),  # 0.621945 * 10000 / (100000 - 10000)
        (20000.0, 100000.0, 0.15548625),  # 0.621945 * 20000 / (100000 - 20000)
        (50000.0, 100000.0, 0.621945),  # 0.621945 * 50000 / (100000 - 50000)
        (75000.0, 100000.0, 1.865835),  # 0.621945 * 75000 / (100000 - 75000)
        (90000.0, 100000.0, 5.597505),  # 0.621945 * 90000 / (100000 - 90000)
    ],
)
def test_humidity_ratio_matches_ashrae_equation(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (0.0, 101325.0, 1e-7),  # max(0.621945 * 0 / (101325 - 0), 1e-7)
        (0.01, 100000.01, 1e-7),  # max(0.621945 * 0.01 / 100000, 1e-7)
        (0.02, 100000.02, 1.24389e-7),  # 0.621945 * 0.02 / (100000.02 - 0.02)
    ],
)
def test_humidity_ratio_minimum(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("vap_pres", [-1e-9, -1.0, -1000.0])
def test_negative_vapor_pressure_raises_value_error(vap_pres):
    with pytest.raises(ValueError):
        GetHumRatioFromVapPres(vap_pres, 101325.0)
