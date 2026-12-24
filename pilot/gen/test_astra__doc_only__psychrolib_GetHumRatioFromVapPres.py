# generated: astra / doc-only / psychrolib.GetHumRatioFromVapPres
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetHumRatioFromVapPres


# ASHRAE Handbook - Fundamentals (2017), ch. 1, eq. 20:
# W = (M_water / M_dry_air) * Pw / (P - Pw)
#   = 0.621945 * Pw / (P - Pw)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (0.0, 101325.0, 0.0),  # 0.621945 * 0 / 101325 = 0
        (100.0, 100100.0, 0.000621945),  # 0.621945 * 100 / 100000
        (500.0, 100500.0, 0.003109725),  # 0.621945 * 500 / 100000
        (1000.0, 101000.0, 0.00621945),  # 0.621945 * 1000 / 100000
        (2000.0, 102000.0, 0.0124389),  # 0.621945 * 2000 / 100000
        (4000.0, 104000.0, 0.0248778),  # 0.621945 * 4000 / 100000
        (5000.0, 85000.0, 0.0388715625),  # 0.621945 * 5000 / 80000
        (10000.0, 110000.0, 0.0621945),  # 0.621945 * 10000 / 100000
        (20000.0, 100000.0, 0.15548625),  # 0.621945 * 20000 / 80000
        (50000.0, 100000.0, 0.621945),  # 0.621945 * 50000 / 50000
        (75000.0, 100000.0, 1.865835),  # 0.621945 * 75000 / 25000
        (90000.0, 100000.0, 5.597505),  # 0.621945 * 90000 / 10000
        (99000.0, 100000.0, 61.572555),  # 0.621945 * 99000 / 1000
    ],
)
def test_humidity_ratio_from_vapor_pressure(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (1325.0, 101325.0, 0.00824077125),  # 0.621945 * 1325 / 100000
        (2325.0, 101325.0, 0.621945 * 2325 / 99000),  # 101325 - 2325 = 99000
        (3170.0, 101325.0, 0.621945 * 3170 / 98155),  # 101325 - 3170 = 98155
        (611.2, 101325.0, 0.621945 * 611.2 / 100713.8),  # 101325 - 611.2 = 100713.8
    ],
)
def test_humidity_ratio_at_standard_atmospheric_pressure(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (1.0, 100001.0, 6.21945e-6),  # 0.621945 * 1 / 100000
        (0.1, 100000.1, 6.21945e-7),  # 0.621945 * 0.1 / 100000
        (0.01, 100000.01, 6.21945e-8),  # 0.621945 * 0.01 / 100000
        (0.001, 100000.001, 6.21945e-9),  # 0.621945 * 0.001 / 100000
    ],
)
def test_humidity_ratio_at_very_low_vapor_pressure(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "vap_pres, pressure, expected",
    [
        (99900.0, 100000.0, 621.323055),  # 0.621945 * 99900 / 100
        (99990.0, 100000.0, 6218.828055),  # 0.621945 * 99990 / 10
        (99999.0, 100000.0, 62193.878055),  # 0.621945 * 99999 / 1
    ],
)
def test_humidity_ratio_near_total_pressure(vap_pres, pressure, expected):
    actual = GetHumRatioFromVapPres(vap_pres, pressure)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
