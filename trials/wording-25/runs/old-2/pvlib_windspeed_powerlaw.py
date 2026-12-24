import numpy as np
import pytest

from pvlib.atmosphere import windspeed_powerlaw


@pytest.mark.parametrize(
    "surface_type, exponent, expected",
    [
        # 5 * (20/10)**0.06 = 5 * 1.042466 = 5.21233
        ("unstable_air_above_open_water_surface", 0.06, 5.21233),
        # 5 * 2**0.10 = 5 * 1.071773 = 5.35887
        ("neutral_air_above_open_water_surface", 0.10, 5.35887),
        # 5 * 2**0.27 = 5 * 1.205808 = 6.02904
        ("stable_air_above_open_water_surface", 0.27, 6.02904),
        # 5 * 2**0.11 = 5 * 1.079228 = 5.39614
        ("unstable_air_above_flat_open_coast", 0.11, 5.39614),
        # 5 * 2**0.16 = 5 * 1.117287 = 5.58644
        ("neutral_air_above_flat_open_coast", 0.16, 5.58644),
        # 5 * 2**0.40 = 5 * 1.319508 = 6.59754
        ("stable_air_above_flat_open_coast", 0.40, 6.59754),
        # 5 * 2**0.27 = 5 * 1.205808 = 6.02904
        ("unstable_air_above_human_inhabited_areas", 0.27, 6.02904),
        # 5 * 2**0.34 = 5 * 1.265757 = 6.32878
        ("neutral_air_above_human_inhabited_areas", 0.34, 6.32878),
        # 5 * 2**0.60 = 5 * 1.515717 = 7.57858
        ("stable_air_above_human_inhabited_areas", 0.60, 7.57858),
    ],
)
def test_surface_type_uses_tabulated_exponent(surface_type, exponent, expected):
    result = windspeed_powerlaw(5.0, 10.0, 20.0, surface_type=surface_type)
    assert result == pytest.approx(expected, rel=1e-5)
    # WS_h = 5 * (20/10)**a with a taken from the documented table
    assert result == pytest.approx(5.0 * 2.0**exponent, rel=1e-12)


def test_explicit_exponent_upward():
    # 3 * (40/10)**0.5 = 3 * 2 = 6
    result = windspeed_powerlaw(3.0, 10.0, 40.0, exponent=0.5)
    assert result == pytest.approx(6.0)


def test_explicit_exponent_downward():
    # 6 * (10/40)**0.5 = 6 * 0.5 = 3
    result = windspeed_powerlaw(6.0, 40.0, 10.0, exponent=0.5)
    assert result == pytest.approx(3.0)


def test_unit_exponent_is_linear_in_height():
    # 4 * (25/10)**1 = 10
    result = windspeed_powerlaw(4.0, 10.0, 25.0, exponent=1.0)
    assert result == pytest.approx(10.0)


def test_same_height_returns_reference_speed():
    # 7.3 * (10/10)**0.219 = 7.3
    result = windspeed_powerlaw(7.3, 10.0, 10.0, exponent=0.219)
    assert result == pytest.approx(7.3)


def test_sandia_exponent_from_30_ft_to_10_m():
    # 4 * (10/9.144)**0.219 = 4 * 1.019791 = 4.07916
    result = windspeed_powerlaw(4.0, 9.144, 10.0, exponent=0.219)
    assert result == pytest.approx(4.07916, rel=1e-5)


def test_array_wind_speed():
    speeds = np.array([0.0, 1.0, 2.5, 10.0])
    result = windspeed_powerlaw(speeds, 10.0, 40.0, exponent=0.5)
    # each speed * (40/10)**0.5 = speed * 2
    np.testing.assert_allclose(result, np.array([0.0, 2.0, 5.0, 20.0]))


def test_negative_wind_speed_gives_nan():
    # documented: negative reference wind speed returns NaN
    result = windspeed_powerlaw(-5.0, 10.0, 20.0, exponent=0.2)
    assert np.isnan(result)


def test_negative_wind_speed_in_array_gives_nan_elementwise():
    result = windspeed_powerlaw(np.array([-1.0, 3.0]), 10.0, 40.0,
                                exponent=0.5)
    # negative entry -> NaN; 3 * (40/10)**0.5 = 6
    np.testing.assert_allclose(result, np.array([np.nan, 6.0]))


def test_negative_reference_height_gives_nan():
    # documented: negative reference height returns NaN
    result = windspeed_powerlaw(5.0, -10.0, 20.0, exponent=0.2)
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


# LOOKS WRONG: the Sandia test site is said to be in Albuquerque, but the cited title says "Las Cruses"; I would expect one location, spelled "Las Cruces" if that is the site, since the two statements conflict.
# LOOKS WRONG: "the equation returns a value of NaN" for negative wind speed; I would expect this to be described as an added rule, since the stated power law gives a negative speed for a negative reference speed and positive heights.
