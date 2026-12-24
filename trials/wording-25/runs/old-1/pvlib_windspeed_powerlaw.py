import numpy as np
import pytest

from pvlib.atmosphere import windspeed_powerlaw


RTOL = 1e-10

SURFACE_EXPONENTS = [
    ("unstable_air_above_open_water_surface", 0.06),   # 5 * 10**0.06 ~ 5.7408
    ("neutral_air_above_open_water_surface", 0.10),    # 5 * 10**0.10 ~ 6.2946
    ("stable_air_above_open_water_surface", 0.27),     # 5 * 10**0.27 ~ 9.3104
    ("unstable_air_above_flat_open_coast", 0.11),      # 5 * 10**0.11 ~ 6.4412
    ("neutral_air_above_flat_open_coast", 0.16),       # 5 * 10**0.16 ~ 7.2272
    ("stable_air_above_flat_open_coast", 0.40),        # 5 * 10**0.40 ~ 12.5594
    ("unstable_air_above_human_inhabited_areas", 0.27),  # 5 * 10**0.27 ~ 9.3104
    ("neutral_air_above_human_inhabited_areas", 0.34),   # 5 * 10**0.34 ~ 10.9388
    ("stable_air_above_human_inhabited_areas", 0.60),    # 5 * 10**0.60 ~ 19.9054
]


@pytest.mark.parametrize("surface_type, a", SURFACE_EXPONENTS)
def test_surface_type_uses_table_exponent(surface_type, a):
    result = windspeed_powerlaw(5.0, 10.0, 100.0, surface_type=surface_type)
    # WS = 5 * (100 / 10)**a = 5 * 10**a
    assert result == pytest.approx(5.0 * 10.0**a, rel=RTOL)


@pytest.mark.parametrize("surface_type, a", SURFACE_EXPONENTS)
def test_surface_type_downward_extrapolation(surface_type, a):
    result = windspeed_powerlaw(8.0, 10.0, 2.0, surface_type=surface_type)
    # WS = 8 * (2 / 10)**a = 8 * 0.2**a
    assert result == pytest.approx(8.0 * 0.2**a, rel=RTOL)


def test_explicit_exponent_square_root():
    result = windspeed_powerlaw(4.0, 10.0, 40.0, exponent=0.5)
    # 4 * (40 / 10)**0.5 = 4 * 2 = 8
    assert result == pytest.approx(8.0, rel=RTOL)


def test_explicit_exponent_linear():
    result = windspeed_powerlaw(3.0, 10.0, 20.0, exponent=1.0)
    # 3 * (20 / 10)**1 = 6
    assert result == pytest.approx(6.0, rel=RTOL)


def test_sandia_exponent_and_reference_height():
    result = windspeed_powerlaw(4.0, 9.144, 18.288, exponent=0.219)
    # 4 * (18.288 / 9.144)**0.219 = 4 * 2**0.219 ~ 4 * 1.16393 = 4.6557
    assert result == pytest.approx(4.0 * 2.0**0.219, rel=RTOL)


def test_same_height_returns_reference_speed():
    result = windspeed_powerlaw(7.3, 10.0, 10.0, exponent=0.219)
    # 7.3 * 1**0.219 = 7.3
    assert result == pytest.approx(7.3, rel=RTOL)


def test_round_trip_recovers_reference_speed():
    up = windspeed_powerlaw(6.0, 2.0, 50.0, exponent=0.16)
    down = windspeed_powerlaw(up, 50.0, 2.0, exponent=0.16)
    # 6 * 25**0.16 * (1 / 25)**0.16 = 6
    assert down == pytest.approx(6.0, rel=RTOL)


def test_array_wind_speed():
    speeds = np.array([0.0, 1.0, 2.5, 10.0])
    result = windspeed_powerlaw(speeds, 10.0, 40.0, exponent=0.5)
    # each speed * (40 / 10)**0.5 = speed * 2
    np.testing.assert_allclose(result, [0.0, 2.0, 5.0, 20.0], rtol=RTOL)


def test_negative_wind_speed_gives_nan():
    result = windspeed_powerlaw(-5.0, 10.0, 20.0, exponent=0.2)
    # documented: negative wind speed returns NaN
    assert np.isnan(result)


def test_negative_reference_height_gives_nan():
    result = windspeed_powerlaw(5.0, -10.0, 20.0, exponent=0.2)
    # documented: negative reference height returns NaN
    assert np.isnan(result)


def test_array_negative_wind_speed_only_affects_that_element():
    speeds = np.array([-1.0, 3.0])
    result = windspeed_powerlaw(speeds, 10.0, 20.0, exponent=1.0)
    # [-1 -> NaN, 3 * (20 / 10)**1 = 6]
    np.testing.assert_allclose(result, [np.nan, 6.0], rtol=RTOL)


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


# LOOKS WRONG: the Notes place the Sandia test site in Albuquerque but the cited report title says "Las Cruses, New Mexico"; I would expect Las Cruces in both, since the title names the southwest residential experiment station there (also misspelled "Cruses").
