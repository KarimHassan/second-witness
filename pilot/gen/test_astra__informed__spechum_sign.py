# generated: astra / informed / spechum-sign
import numpy as np
import pytest
import psychrolib
from psychrolib import GetSpecificHumFromHumRatio

psychrolib.SetUnitSystem(psychrolib.SI)


# ASHRAE (2017), chapter 1, equation 9b:
# W = m_water / m_dry_air
# q = m_water / (m_dry_air + m_water) = W / (1 + W)
@pytest.mark.parametrize(
    "hum_ratio, expected",
    [
        (0.0001, 1 / 10001),  # 1 kg water / (10000 + 1) kg moist air
        (0.001, 1 / 1001),  # 1 kg water / (1000 + 1) kg moist air
        (0.005, 1 / 201),  # 1 kg water / (200 + 1) kg moist air
        (0.01, 1 / 101),  # 1 kg water / (100 + 1) kg moist air
        (0.015, 3 / 203),  # 3 kg water / (200 + 3) kg moist air
        (0.02, 1 / 51),  # 1 kg water / (50 + 1) kg moist air
        (0.05, 1 / 21),  # 1 kg water / (20 + 1) kg moist air
        (0.1, 1 / 11),  # 1 kg water / (10 + 1) kg moist air
        (0.25, 1 / 5),  # 1 kg water / (4 + 1) kg moist air
        (0.5, 1 / 3),  # 1 kg water / (2 + 1) kg moist air
        (1.0, 1 / 2),  # 1 kg water / (1 + 1) kg moist air
        (2.0, 2 / 3),  # 2 kg water / (1 + 2) kg moist air
        (10.0, 10 / 11),  # 10 kg water / (1 + 10) kg moist air
    ],
)
def test_specific_humidity_from_mass_definition(hum_ratio, expected):
    actual = GetSpecificHumFromHumRatio(hum_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("hum_ratio", [0.0, 1e-12, 5e-8, 1e-7])
def test_minimum_humidity_ratio_bound(hum_ratio):
    # PsychroLib bounds the humidity ratio at 1e-7 kg/kg.
    expected = 1 / 10000001  # 1e-7 / (1 + 1e-7) = 1 / (10000000 + 1)
    actual = GetSpecificHumFromHumRatio(hum_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("hum_ratio", [-1e-12, -1e-7, -0.01, -1.0])
def test_negative_humidity_ratio_raises_value_error(hum_ratio):
    with pytest.raises(ValueError):
        GetSpecificHumFromHumRatio(hum_ratio)
