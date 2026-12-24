# generated: astra / undocumented / spechum-sign
import numpy as np
import pytest
import psychrolib
from psychrolib import GetSpecificHumFromHumRatio

psychrolib.SetUnitSystem(psychrolib.SI)


@pytest.mark.parametrize(
    "water_mass, dry_air_mass",
    [
        (0.001, 1.0),
        (0.005, 1.0),
        (0.010, 1.0),
        (0.020, 1.0),
        (0.050, 1.0),
        (0.1, 1.0),
        (0.5, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (1.0, 100.0),
    ],
)
def test_specific_humidity_from_mass_definition(water_mass, dry_air_mass):
    humidity_ratio = water_mass / dry_air_mass
    expected = water_mass / (dry_air_mass + water_mass)
    actual = GetSpecificHumFromHumRatio(humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [0.0, 1e-12, 1e-8, 1e-7])
def test_minimum_humidity_ratio(humidity_ratio):
    expected = 1e-7 / (1.0 + 1e-7)
    actual = GetSpecificHumFromHumRatio(humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("humidity_ratio", [-1e-12, -0.001, -0.1, -1.0])
def test_negative_humidity_ratio_raises_value_error(humidity_ratio):
    with pytest.raises(ValueError):
        GetSpecificHumFromHumRatio(humidity_ratio)


@pytest.mark.parametrize("humidity_ratio", [1e-6, 0.01, 0.1, 0.5, 0.99, 1.01, 10.0])
def test_specific_humidity_is_a_physical_mass_fraction(humidity_ratio):
    specific_humidity = GetSpecificHumFromHumRatio(humidity_ratio)
    assert 0.0 < specific_humidity < 1.0
    assert specific_humidity < humidity_ratio


def test_specific_humidity_increases_with_humidity_ratio():
    humidity_ratios = np.array([1e-7, 1e-5, 0.001, 0.01, 0.1, 0.5, 0.9, 1.1, 10.0])
    specific_humidities = np.array(
        [GetSpecificHumFromHumRatio(ratio) for ratio in humidity_ratios]
    )
    assert np.all(np.diff(specific_humidities) > 0.0)
