import numpy as np
import pytest

from windpowerlib.power_curves import smooth_power_curve

# Table on a 0.5 m/s grid, so the default block width needs no interpolation.
SPEEDS = np.arange(0.0, 40.5, 0.5)


def value_at(result, speed):
    wind_speeds = np.asarray(result["wind_speed"], dtype=float)
    index = np.flatnonzero(np.isclose(wind_speeds, speed))
    assert len(index) == 1
    return float(np.asarray(result["value"])[index[0]])


def impulse(speed, height=1000.0):
    values = np.zeros_like(SPEEDS)
    values[np.isclose(SPEEDS, speed)] = height
    return values


def test_result_has_documented_columns_and_wind_speeds():
    result = smooth_power_curve(SPEEDS, 100.0 * SPEEDS, turbulence_intensity=0.1)
    assert {"wind_speed", "value"} <= set(result.columns)
    np.testing.assert_allclose(np.asarray(result["wind_speed"]), SPEEDS)


def test_constant_power_is_preserved():
    result = smooth_power_curve(
        SPEEDS, np.full_like(SPEEDS, 1000.0), turbulence_intensity=0.1
    )
    # sigma = 10 * 0.1 = 1; the Gaussian weights times 0.5 sum to 1.
    assert value_at(result, 10.0) == pytest.approx(1000.0, rel=1e-6)


def test_linear_power_is_unchanged_with_zero_mean():
    result = smooth_power_curve(SPEEDS, 100.0 * SPEEDS, turbulence_intensity=0.1)
    # A symmetric kernel centred at 10 gives 100 * 10 = 1000.
    assert value_at(result, 10.0) == pytest.approx(1000.0, rel=1e-6)


def test_positive_mean_shifts_weight_to_lower_speeds():
    result = smooth_power_curve(
        SPEEDS, 100.0 * SPEEDS, mean_gauss=1.0, turbulence_intensity=0.1
    )
    # (v_std - v_i - mu) = 0 at v_i = 10 - 1 = 9, so 100 * 9 = 900.
    assert value_at(result, 10.0) == pytest.approx(900.0, rel=1e-6)


@pytest.mark.parametrize(
    "speed, expected",
    [
        (10.0, 101.0),  # sigma = 1: 10**2 + 1**2 = 101
        (20.0, 404.0),  # sigma = 2: 20**2 + 2**2 = 404
    ],
)
def test_sigma_is_wind_speed_times_turbulence_intensity(speed, expected):
    result = smooth_power_curve(SPEEDS, SPEEDS**2, turbulence_intensity=0.1)
    assert value_at(result, speed) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    "speed, expected",
    [
        # sigma = 1: 0.5 * 1000 * exp(-(10-12)**2 / 2) / sqrt(2*pi)
        # = 500 * 0.053990967 = 26.995483
        (10.0, 26.995483),
        # sigma = 1.2: 0.5 * 1000 * 1 / (1.2 * sqrt(2*pi))
        # = 500 * 0.332451900 = 166.225950
        (12.0, 166.225950),
    ],
)
def test_single_point_power_curve(speed, expected):
    result = smooth_power_curve(SPEEDS, impulse(12.0), turbulence_intensity=0.1)
    assert value_at(result, speed) == pytest.approx(expected, rel=1e-6)


def test_block_width_is_the_interval_length():
    result = smooth_power_curve(
        SPEEDS, impulse(12.0), block_width=1.0, turbulence_intensity=0.1
    )
    # 1.0 * 1000 * exp(-2) / sqrt(2*pi) = 1000 * 0.053990967 = 53.990967
    assert value_at(result, 10.0) == pytest.approx(53.990967, rel=1e-6)


def test_wind_speed_range_limits_the_sum():
    narrow = smooth_power_curve(
        SPEEDS, impulse(18.0), wind_speed_range=5.0, turbulence_intensity=0.5
    )
    wide = smooth_power_curve(
        SPEEDS, impulse(18.0), wind_speed_range=15.0, turbulence_intensity=0.5
    )
    # 18 m/s is 8 m/s from 10 m/s, outside a range of 5: no contribution.
    assert value_at(narrow, 10.0) == pytest.approx(0.0, abs=1e-9)
    # sigma = 5: 0.5 * 1000 * exp(-64/50) / (5 * sqrt(2*pi))
    # = 500 * 0.079788456 * 0.278037300 = 11.092083
    assert value_at(wide, 10.0) == pytest.approx(11.092083, rel=1e-6)


# LOOKS WRONG: Staffell_Pfenninger is given as sigma = 0.6 * 0.2 * v_std, I would expect sigma = 0.6 + 0.2 * v_std, as I recall the cited paper (not checked here), so I wrote no test of this method's values.
# LOOKS WRONG: reference [4] is dated 2005, I would expect 2016, the year I recall for Staffell and Pfenninger's bias-corrected reanalysis paper.
# LOOKS WRONG: the optional parameter is documented as "turbulence intensity", I would expect "turbulence_intensity", as a keyword name cannot be written directly with a space.
# LOOKS WRONG: reference [2] gives both a 2004 conference date and the year 2000, I would expect one consistent year.

# NOT SETTLED: how P(v_i) is obtained between tabulated speeds and beyond the table: should it be linearly interpolated, and set to zero or held at the end value outside?
