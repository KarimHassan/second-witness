import numpy as np
import pytest

from pvlib.atmosphere import windspeed_powerlaw


# Each value is 5 * (100 / 10) ** a = 5 * 10 ** a, with a from the documented table.
@pytest.mark.parametrize("surface_type, expected", [
    # 5 * 10**0.06 = 5 * 1.148153621
    ("unstable_air_above_open_water_surface", 5.740768107),
    # 5 * 10**0.10 = 5 * 1.258925412
    ("neutral_air_above_open_water_surface", 6.294627059),
    # 5 * 10**0.27 = 5 * 1.862087137
    ("stable_air_above_open_water_surface", 9.310435683),
    # 5 * 10**0.11 = 5 * 1.288249552
    ("unstable_air_above_flat_open_coast", 6.441247758),
    # 5 * 10**0.16 = 5 * 1.445439771
    ("neutral_air_above_flat_open_coast", 7.227198854),
    # 5 * 10**0.40 = 5 * 2.511886432
    ("stable_air_above_flat_open_coast", 12.559432158),
    # 5 * 10**0.27 = 5 * 1.862087137
    ("unstable_air_above_human_inhabited_areas", 9.310435683),
    # 5 * 10**0.34 = 5 * 2.187761624
    ("neutral_air_above_human_inhabited_areas", 10.938808120),
    # 5 * 10**0.60 = 5 * 3.981071706
    ("stable_air_above_human_inhabited_areas", 19.905358530),
])
def test_surface_types(surface_type, expected):
    result = windspeed_powerlaw(5.0, 10.0, 100.0, surface_type=surface_type)
    assert result == pytest.approx(expected, rel=1e-8)


def test_explicit_exponent_upward():
    # 4 * (40 / 10) ** 0.5 = 4 * 2 = 8
    result = windspeed_powerlaw(4.0, 10.0, 40.0, exponent=0.5)
    assert result == pytest.approx(8.0)


def test_explicit_exponent_downward():
    # 8 * (10 / 40) ** 0.5 = 8 * 0.5 = 4
    result = windspeed_powerlaw(8.0, 40.0, 10.0, exponent=0.5)
    assert result == pytest.approx(4.0)


def test_sandia_exponent():
    # 2 * (91.44 / 9.144) ** 0.219 = 2 * 10**0.219 = 2 * 1.655770
    result = windspeed_powerlaw(2.0, 9.144, 91.44, exponent=0.219)
    assert result == pytest.approx(3.311540, rel=1e-6)


def test_same_height_returns_reference_speed():
    # 7 * (10 / 10) ** 0.34 = 7
    result = windspeed_powerlaw(7.0, 10.0, 10.0, exponent=0.34)
    assert result == pytest.approx(7.0)


def test_array_wind_speed():
    # ratio = (20 / 10) ** 1 = 2, so [1, 2.5, 6] -> [2, 5, 12]
    result = windspeed_powerlaw(np.array([1.0, 2.5, 6.0]), 10.0, 20.0,
                                exponent=1.0)
    np.testing.assert_allclose(result, [2.0, 5.0, 12.0])


def test_negative_wind_speed_gives_nan():
    # documented: negative wind speed returns NaN
    result = windspeed_powerlaw(-3.0, 10.0, 20.0, exponent=0.5)
    assert np.isnan(result)


def test_negative_reference_height_gives_nan():
    # documented: negative reference height returns NaN
    result = windspeed_powerlaw(3.0, -10.0, 20.0, exponent=0.5)
    assert np.isnan(result)


def test_neither_exponent_nor_surface_type_raises():
    with pytest.raises(ValueError):
        windspeed_powerlaw(5.0, 10.0, 20.0)


def test_both_exponent_and_surface_type_raises():
    with pytest.raises(ValueError):
        windspeed_powerlaw(
            5.0, 10.0, 20.0, exponent=0.2,
            surface_type="neutral_air_above_flat_open_coast")


def test_invalid_surface_type_raises():
    with pytest.raises(KeyError):
        windspeed_powerlaw(5.0, 10.0, 20.0, surface_type="not_a_surface")


# LOOKS WRONG: the Notes put the Sandia test site in Albuquerque, but the title of reference [3] says the southwest residential experiment station in Las Cruces (spelled "Las Cruses"), so I would expect Las Cruces or an explanation of the difference.
