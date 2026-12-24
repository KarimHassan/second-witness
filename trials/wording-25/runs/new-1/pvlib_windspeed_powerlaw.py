import numpy as np
import pytest

from pvlib.atmosphere import windspeed_powerlaw


@pytest.mark.parametrize(
    "surface_type, expected",
    [
        # 10 * (100 / 10)**0.06
        ("unstable_air_above_open_water_surface", 11.481536215),
        # 10 * 10**0.10
        ("neutral_air_above_open_water_surface", 12.589254118),
        # 10 * 10**0.27
        ("stable_air_above_open_water_surface", 18.620871367),
        # 10 * 10**0.11
        ("unstable_air_above_flat_open_coast", 12.882495517),
        # 10 * 10**0.16
        ("neutral_air_above_flat_open_coast", 14.454397707),
        # 10 * 10**0.40
        ("stable_air_above_flat_open_coast", 25.118864315),
        # 10 * 10**0.27
        ("unstable_air_above_human_inhabited_areas", 18.620871367),
        # 10 * 10**0.34
        ("neutral_air_above_human_inhabited_areas", 21.877616239),
        # 10 * 10**0.60
        ("stable_air_above_human_inhabited_areas", 39.810717055),
    ],
)
def test_surface_type_uses_table_exponent(surface_type, expected):
    result = windspeed_powerlaw(10.0, 10.0, 100.0, surface_type=surface_type)
    assert result == pytest.approx(expected, rel=1e-9)


def test_explicit_exponent_upward():
    # 5 * (20 / 10)**0.1 = 5 * 1.0717734625 = 5.3588673127
    result = windspeed_powerlaw(5.0, 10.0, 20.0, exponent=0.1)
    assert result == pytest.approx(5.3588673127, rel=1e-9)


def test_explicit_exponent_downward():
    # 8 * (2.5 / 10)**0.5 = 8 * 0.5 = 4
    result = windspeed_powerlaw(8.0, 10.0, 2.5, exponent=0.5)
    assert result == pytest.approx(4.0)


def test_sandia_exponent_and_reference_height():
    # 4 * (18.288 / 9.144)**0.219 = 4 * 2**0.219 = 4.655706
    result = windspeed_powerlaw(4.0, 9.144, 18.288, exponent=0.219)
    assert result == pytest.approx(4.655706, rel=1e-6)


def test_same_height_returns_reference_speed():
    # 7 * (10 / 10)**0.34 = 7
    result = windspeed_powerlaw(7.0, 10.0, 10.0, exponent=0.34)
    assert result == pytest.approx(7.0)


def test_array_wind_speed():
    # (40 / 10)**0.5 = 2, so each speed doubles
    speeds = np.array([0.0, 1.0, 3.5])
    result = windspeed_powerlaw(speeds, 10.0, 40.0, exponent=0.5)
    np.testing.assert_allclose(result, [0.0, 2.0, 7.0])


def test_negative_wind_speed_returns_nan():
    result = windspeed_powerlaw(-5.0, 10.0, 20.0, exponent=0.1)
    assert np.isnan(result)


def test_negative_wind_speed_in_array_returns_nan_only_there():
    # (40 / 10)**0.5 = 2, so 3 -> 6
    result = windspeed_powerlaw(np.array([-1.0, 3.0]), 10.0, 40.0,
                                exponent=0.5)
    np.testing.assert_allclose(result, [np.nan, 6.0])


def test_negative_reference_height_returns_nan():
    result = windspeed_powerlaw(5.0, -10.0, 20.0, exponent=0.1)
    assert np.isnan(result)


def test_both_heights_negative_returns_nan():
    result = windspeed_powerlaw(5.0, -10.0, -20.0, exponent=0.1)
    assert np.isnan(result)


def test_neither_exponent_nor_surface_type_raises():
    with pytest.raises(ValueError):
        windspeed_powerlaw(5.0, 10.0, 20.0)


def test_both_exponent_and_surface_type_raises():
    with pytest.raises(ValueError):
        windspeed_powerlaw(
            5.0, 10.0, 20.0, exponent=0.1,
            surface_type="neutral_air_above_flat_open_coast")


def test_invalid_surface_type_raises():
    with pytest.raises(KeyError):
        windspeed_powerlaw(5.0, 10.0, 20.0, surface_type="not_a_surface")


# LOOKS WRONG: the Notes place the Sandia test site in Albuquerque but the title of [3] says Las Cruces, so I would expect both to name the same site.

# NOT SETTLED: the NaN rule names "reference heights" and wind speed; should a negative height_desired with a positive height_reference also return NaN?

# WORDING: "Las Cruses" should be "Las Cruces".
# WORDING: the table caption's "[1_]" is a broken citation and should be "[1]_".
