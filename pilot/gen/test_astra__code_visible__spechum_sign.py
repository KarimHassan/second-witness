# generated: astra / code-visible / spechum-sign
import numpy as np
import pytest
import psychrolib
from psychrolib import GetSpecificHumFromHumRatio

psychrolib.SetUnitSystem(psychrolib.SI)


@pytest.mark.parametrize(
    "water_mass, dry_air_mass",
    [
        (0.001, 1.0),
        (0.01, 1.0),
        (0.025, 1.0),
        (0.05, 2.0),
        (0.1, 1.0),
        (1.0, 2.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (10.0, 1.0),
    ],
)
def test_specific_humidity_from_component_masses(water_mass, dry_air_mass):
    humidity_ratio = water_mass / dry_air_mass
    expected = water_mass / (water_mass + dry_air_mass)
    actual = GetSpecificHumFromHumRatio(humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "humidity_ratio",
    [
        0.0,
        1e-12,
        psychrolib.MIN_HUM_RATIO / 2.0,
        np.nextafter(psychrolib.MIN_HUM_RATIO, 0.0),
        psychrolib.MIN_HUM_RATIO,
    ],
)
def test_minimum_humidity_ratio_floor(humidity_ratio):
    minimum = psychrolib.MIN_HUM_RATIO
    expected = minimum / (1.0 + minimum)
    actual = GetSpecificHumFromHumRatio(humidity_ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "humidity_ratio",
    [
        np.nextafter(psychrolib.MIN_HUM_RATIO, np.inf),
        1e-6,
        1e-4,
        0.005,
        0.012,
        0.02,
        0.1,
        0.5,
        0.999999,
        1.0,
        1.000001,
        5.0,
        1000.0,
    ],
)
def test_specific_humidity_satisfies_mass_balance(humidity_ratio):
    specific_humidity = GetSpecificHumFromHumRatio(humidity_ratio)
    assert 0.0 < specific_humidity < 1.0
    np.testing.assert_allclose(
        specific_humidity,
        humidity_ratio * (1.0 - specific_humidity),
        rtol=1e-12,
        atol=0.0,
    )


def test_specific_humidity_increases_with_humidity_ratio():
    ratios = np.geomspace(psychrolib.MIN_HUM_RATIO, 100.0, 101)
    specific_humidities = np.array(
        [GetSpecificHumFromHumRatio(float(ratio)) for ratio in ratios]
    )
    assert np.all(np.diff(specific_humidities) > 0.0)


@pytest.mark.parametrize("humidity_ratio", [-1e-15, -1e-7, -0.01, -1.0, -100.0])
def test_negative_humidity_ratio_raises_value_error(humidity_ratio):
    with pytest.raises(ValueError):
        GetSpecificHumFromHumRatio(humidity_ratio)
