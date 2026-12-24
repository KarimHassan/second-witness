import numpy as np
import pytest

from pvlib.atmosphere import windspeed_powerlaw


SURFACE_EXPONENTS = [
    ("unstable_air_above_open_water_surface", 0.06),
    ("neutral_air_above_open_water_surface", 0.10),
    ("stable_air_above_open_water_surface", 0.27),
    ("unstable_air_above_flat_open_coast", 0.11),
    ("neutral_air_above_flat_open_coast", 0.16),
    ("stable_air_above_flat_open_coast", 0.40),
    ("unstable_air_above_human_inhabited_areas", 0.27),
    ("neutral_air_above_human_inhabited_areas", 0.34),
    ("stable_air_above_human_inhabited_areas", 0.60),
]


@pytest.mark.parametrize("surface_type, a", SURFACE_EXPONENTS)
def test_surface_type_uses_table_exponent(surface_type, a):
    result = windspeed_powerlaw(5.0, 10.0, 80.0, surface_type=surface_type)
    # WS = 5 * (80 / 10)**a = 5 * 8**a, with a from the documented table
    expected = 5.0 * 8.0 ** a
    assert result == pytest.approx(expected, rel=1e-12)


def test_explicit_exponent_upward():
    result = windspeed_powerlaw(4.0, 10.0, 40.0, exponent=0.5)
    # 4 * (40 / 10)**0.5 = 4 * 2 = 8
    assert result == pytest.approx(8.0)


def test_explicit_exponent_downward():
    result = windspeed_powerlaw(8.0, 40.0, 10.0, exponent=0.5)
    # 8 * (10 / 40)**0.5 = 8 * 0.5 = 4
    assert result == pytest.approx(4.0)


def test_sandia_exponent_and_reference_height():
    result = windspeed_powerlaw(3.0, 9.144, 18.288, exponent=0.219)
    # 3 * (18.288 / 9.144)**0.219 = 3 * 2**0.219
    assert result == pytest.approx(3.0 * 2.0 ** 0.219)


def test_same_height_returns_reference_speed():
    result = windspeed_powerlaw(6.5, 10.0, 10.0, exponent=0.34)
    # 6.5 * (10 / 10)**0.34 = 6.5
    assert result == pytest.approx(6.5)


def test_negative_exponent_follows_equation():
    result = windspeed_powerlaw(6.0, 10.0, 20.0, exponent=-1.0)
    # 6 * (20 / 10)**-1 = 3
    assert result == pytest.approx(3.0)


def test_array_wind_speed():
    speeds = np.array([1.0, 2.5, 10.0])
    result = windspeed_powerlaw(speeds, 2.0, 8.0, exponent=0.5)
    # (8 / 2)**0.5 = 2, so [1, 2.5, 10] * 2 = [2, 5, 20]
    np.testing.assert_allclose(result, np.array([2.0, 5.0, 20.0]))


def test_negative_wind_speed_returns_nan():
    result = windspeed_powerlaw(-5.0, 10.0, 20.0, exponent=0.16)
    # documented: negative wind speed gives NaN
    assert np.isnan(result)


def test_negative_wind_speed_in_array_returns_nan_only_there():
    result = windspeed_powerlaw(np.array([-1.0, 3.0]), 10.0, 40.0,
                                exponent=0.5)
    # first element is negative -> NaN; 3 * (40 / 10)**0.5 = 6
    np.testing.assert_allclose(result, np.array([np.nan, 6.0]))


def test_negative_reference_height_returns_nan():
    result = windspeed_powerlaw(5.0, -10.0, 20.0, exponent=0.16)
    # documented: negative reference height gives NaN
    assert np.isnan(result)


def test_neither_exponent_nor_surface_type_raises():
    with pytest.raises(ValueError):
        windspeed_powerlaw(5.0, 10.0, 20.0)


def test_both_exponent_and_surface_type_raises():
    with pytest.raises(ValueError):
        windspeed_powerlaw(
            5.0, 10.0, 20.0, exponent=0.1,
            surface_type="neutral_air_above_open_water_surface")


def test_invalid_surface_type_raises():
    with pytest.raises(KeyError):
        windspeed_powerlaw(5.0, 10.0, 20.0, surface_type="not_a_surface")


# LOOKS WRONG: NaN is said to follow from "the equation" for negative wind speed or reference heights, I would expect an explicit masking rule, since the equation gives a finite negative speed for negative WS_ref and a finite value when both heights are negative.
# LOOKS WRONG: the Sandia test site is given as Albuquerque, I would expect Las Cruces, since the cited report's title places the southwest residential experiment station there.

# WORDING: "Las Cruses" should be "Las Cruces".
# WORDING: the table caption reference "[1_]" should be "[1]_".
