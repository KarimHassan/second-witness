import numpy as np
import pytest

from pvlib.atmosphere import windspeed_powerlaw


@pytest.mark.parametrize(
    "speed, h_ref, h, exponent, expected",
    [
        (5.0, 10.0, 40.0, 0.5, 10.0),   # 5 * (40/10)^0.5 = 5 * 2
        (4.0, 10.0, 20.0, 1.0, 8.0),    # 4 * (20/10)^1 = 4 * 2
        (12.0, 40.0, 10.0, 0.5, 6.0),   # 12 * (10/40)^0.5 = 12 * 0.5
        (3.0, 2.0, 16.0, 1 / 3, 6.0),   # 3 * (16/2)^(1/3) = 3 * 2
        (7.0, 10.0, 50.0, 0.0, 7.0),    # 7 * 5^0 = 7
        (8.0, 10.0, 20.0, -1.0, 4.0),   # 8 * 2^-1 = 4
    ],
)
def test_explicit_exponent(speed, h_ref, h, exponent, expected):
    result = windspeed_powerlaw(speed, h_ref, h, exponent=exponent)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "surface_type, expected",
    [
        # expected = 5 * (100/10)^a = 5 * 10^a
        ("unstable_air_above_open_water_surface", 5.740768),   # 5 * 1.1481536
        ("neutral_air_above_open_water_surface", 6.294627),    # 5 * 1.2589254
        ("stable_air_above_open_water_surface", 9.310436),     # 5 * 1.8620871
        ("unstable_air_above_flat_open_coast", 6.441248),      # 5 * 1.2882496
        ("neutral_air_above_flat_open_coast", 7.227199),       # 5 * 1.4454398
        ("stable_air_above_flat_open_coast", 12.559432),       # 5 * 2.5118864
        ("unstable_air_above_human_inhabited_areas", 9.310436),  # 5 * 1.8620871
        ("neutral_air_above_human_inhabited_areas", 10.938808),  # 5 * 2.1877616
        ("stable_air_above_human_inhabited_areas", 19.905359),   # 5 * 3.9810717
    ],
)
def test_surface_type_uses_tabulated_exponent(surface_type, expected):
    result = windspeed_powerlaw(5.0, 10.0, 100.0, surface_type=surface_type)
    assert result == pytest.approx(expected, rel=1e-6)


def test_same_height_returns_reference_speed():
    # 6.3 * (10/10)^0.219 = 6.3
    result = windspeed_powerlaw(6.3, 10.0, 10.0, exponent=0.219)
    assert result == pytest.approx(6.3)


def test_sandia_exponent_from_30_ft():
    # 4 * (18.288/9.144)^0.219 = 4 * 2^0.219 = 4 * 1.1639 = 4.6557
    result = windspeed_powerlaw(4.0, 9.144, 18.288, exponent=0.219)
    assert result == pytest.approx(4.0 * 2.0 ** 0.219, rel=1e-12)


def test_array_wind_speed():
    speed = np.array([0.0, 2.0, 5.0])
    result = windspeed_powerlaw(speed, 10.0, 40.0, exponent=0.5)
    # each speed * (40/10)^0.5 = speed * 2
    np.testing.assert_allclose(result, np.array([0.0, 4.0, 10.0]))


def test_negative_wind_speed_gives_nan():
    speed = np.array([-3.0, 3.0])
    with np.errstate(invalid="ignore"):
        result = windspeed_powerlaw(speed, 10.0, 40.0, exponent=0.5)
    # negative speed -> NaN; 3 * 4^0.5 = 6
    np.testing.assert_allclose(result, np.array([np.nan, 6.0]))


def test_negative_reference_height_gives_nan():
    with np.errstate(invalid="ignore"):
        result = windspeed_powerlaw(
            np.array([5.0]), np.float64(-10.0), 40.0, exponent=0.2)
    assert np.all(np.isnan(result))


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


# LOOKS WRONG: the Notes place the Sandia test site in Albuquerque, but the title of reference [3] places the station in Las Cruces, so I would expect both to name the same site.
# LOOKS WRONG: NaN is promised for negative "reference heights or wind speed", but I would expect height_desired to be covered too, since a negative value also gives no physical result and there is only one reference height.

# WORDING: "Las Cruses" should be "Las Cruces"; "([1_], Table 2.3)" should be "([1]_, Table 2.3)".
# WORDING: "If neither of ``exponent`` nor a ``surface_type`` is given" should drop "of", and "both ... is given" should be "both ... are given".
