# generated: astra / doc-only / psychrolib.GetSpecificHumFromHumRatio
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)

from psychrolib import GetSpecificHumFromHumRatio


# ASHRAE Fundamentals (2017), Chapter 1, Equation 9b:
# W = m_water / m_dry_air
# q = m_water / (m_dry_air + m_water) = W / (1 + W)


@pytest.mark.parametrize(
    "hum_ratio, expected",
    [
        (0.0, 0.0),  # 0 / (1 + 0) = 0
        (1e-10, 9.999999999e-11),  # 1e-10 / (1 + 1e-10)
        (1e-8, 9.999999900000002e-9),  # 1e-8 / (1 + 1e-8)
        (1e-7, 9.9999990000001e-8),  # 1e-7 / (1 + 1e-7)
        (1e-6, 9.99999000001e-7),  # 1e-6 / (1 + 1e-6)
        (0.001, 1 / 1001),  # 0.001 / 1.001 = 1 / 1001
        (0.005, 1 / 201),  # 0.005 / 1.005 = 1 / 201
        (0.01, 1 / 101),  # 0.01 / 1.01 = 1 / 101
        (0.015, 3 / 203),  # 0.015 / 1.015 = 3 / 203
        (0.02, 1 / 51),  # 0.02 / 1.02 = 1 / 51
        (0.025, 1 / 41),  # 0.025 / 1.025 = 1 / 41
        (0.05, 1 / 21),  # 0.05 / 1.05 = 1 / 21
        (0.1, 1 / 11),  # 0.1 / 1.1 = 1 / 11
        (0.25, 0.2),  # 0.25 / 1.25 = 0.2
        (0.5, 1 / 3),  # 0.5 / 1.5 = 1 / 3
        (1.0, 0.5),  # 1 / 2 = 0.5
        (2.0, 2 / 3),  # 2 / 3 = 0.6666666666666666...
        (4.0, 0.8),  # 4 / 5 = 0.8
        (9.0, 0.9),  # 9 / 10 = 0.9
        (99.0, 0.99),  # 99 / 100 = 0.99
        (999999.0, 0.999999),  # 999999 / 1000000 = 0.999999
    ],
)
def test_specific_humidity_matches_ashrae_equation_9b(hum_ratio, expected):
    actual = GetSpecificHumFromHumRatio(hum_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize(
    "water_mass, dry_air_mass, expected",
    [
        (0.0, 2.0, 0.0),  # 0 / (2 + 0) = 0
        (0.01, 0.99, 0.01),  # 0.01 / (0.99 + 0.01) = 0.01
        (0.02, 0.98, 0.02),  # 0.02 / (0.98 + 0.02) = 0.02
        (0.125, 4.875, 0.025),  # 0.125 / (4.875 + 0.125) = 0.025
        (0.5, 9.5, 0.05),  # 0.5 / (9.5 + 0.5) = 0.05
        (3.0, 7.0, 0.3),  # 3 / (7 + 3) = 0.3
        (7.5, 2.5, 0.75),  # 7.5 / (2.5 + 7.5) = 0.75
    ],
)
def test_specific_humidity_matches_mass_definition(
    water_mass, dry_air_mass, expected
):
    hum_ratio = water_mass / dry_air_mass
    actual = GetSpecificHumFromHumRatio(hum_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


def test_specific_humidity_over_logarithmic_range():
    for hum_ratio in np.logspace(-12, 12, 241):
        expected = hum_ratio / (1.0 + hum_ratio)  # q = W / (1 + W)
        actual = GetSpecificHumFromHumRatio(float(hum_ratio))
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


def test_specific_humidity_is_strictly_increasing():
    hum_ratios = np.logspace(-12, 6, 181)
    results = np.array(
        [GetSpecificHumFromHumRatio(float(w)) for w in hum_ratios]
    )
    # dq/dW = 1 / (1 + W)**2 > 0 for every nonnegative W.
    assert np.all(np.diff(results) > 0.0)


@pytest.mark.parametrize("hum_ratio", [1e-10, 1e-6, 0.01, 0.5, 1.0, 10.0, 1e6])
def test_specific_humidity_is_a_mass_fraction(hum_ratio):
    actual = GetSpecificHumFromHumRatio(hum_ratio)
    # For W > 0, 0 < W / (1 + W) < 1 and W / (1 + W) < W.
    assert 0.0 < actual < 1.0
    assert actual < hum_ratio
