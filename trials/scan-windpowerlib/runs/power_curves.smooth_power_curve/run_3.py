import numpy as np
import pytest

from windpowerlib.power_curves import smooth_power_curve

# Tabulated speeds 0.5, 1.0, ..., 40.0 m/s. With block widths of 0.5 or 1.0 m/s
# every v_i inside the table falls on a tabulated speed.
SPEEDS = np.arange(1, 81) * 0.5


def spike_curve():
    """1000 W at 10 m/s and 0 W at every other tabulated speed."""
    return np.where(SPEEDS == 10.0, 1000.0, 0.0)


def value_at(result, wind_speed):
    speeds = np.asarray(result["wind_speed"], dtype=float)
    values = np.asarray(result["value"], dtype=float)
    mask = np.isclose(speeds, wind_speed)
    assert mask.sum() == 1
    return values[mask][0]


def test_result_has_documented_columns_and_input_speeds():
    result = smooth_power_curve(
        SPEEDS, spike_curve(), turbulence_intensity=0.1
    )
    assert {"wind_speed", "value"} <= set(result.columns)
    for speed in (5.0, 10.0, 15.0):
        assert np.isclose(result["wind_speed"], speed).sum() == 1


@pytest.mark.parametrize(
    "speed, expected",
    [
        # sigma=1.0; 0.5*1000*0.39894228/1.0*exp(0) = 199.47114
        (10.0, 199.47114),
        # sigma=0.8; 500*0.49867785*exp(-2**2/(2*0.64)=-3.125) = 10.95519
        (8.0, 10.95519),
        # sigma=1.25; 500*0.31915382*exp(-2.5**2/(2*1.5625)=-2) = 21.59639
        (12.5, 21.59639),
    ],
)
def test_turbulence_intensity_spike(speed, expected):
    result = smooth_power_curve(
        SPEEDS, spike_curve(), turbulence_intensity=0.1
    )
    assert value_at(result, speed) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    "speed, expected",
    [
        # sigma=1.1; x=11-10-1=0; 500*0.39894228/1.1 = 181.33740
        (11.0, 181.33740),
        # sigma=0.9; x=9-10-1=-2; 500*0.44326920*exp(-4/1.62) = 18.76324
        (9.0, 18.76324),
    ],
)
def test_mean_gauss_sign_follows_equation(speed, expected):
    result = smooth_power_curve(
        SPEEDS, spike_curve(), mean_gauss=1.0, turbulence_intensity=0.1
    )
    assert value_at(result, speed) == pytest.approx(expected, rel=1e-5)


def test_block_width_is_the_interval_length():
    result = smooth_power_curve(
        SPEEDS, spike_curve(), block_width=1.0, turbulence_intensity=0.1
    )
    # sigma=1.0; delta_v=1.0; 1.0*1000*0.39894228 = 398.94228
    assert value_at(result, 10.0) == pytest.approx(398.94228, rel=1e-5)


def test_wind_speed_range_limits_the_sum():
    result = smooth_power_curve(
        SPEEDS, spike_curve(), wind_speed_range=1.0, turbulence_intensity=0.1
    )
    # The spike is 2.5 m/s from 12.5 m/s, outside +/-1 m/s: sum = 0
    assert value_at(result, 12.5) == pytest.approx(0.0, abs=1e-9)
    # The spike is at the centre: 500*0.39894228 = 199.47114
    assert value_at(result, 10.0) == pytest.approx(199.47114, rel=1e-5)


def test_constant_power_is_preserved_far_from_edges():
    values = np.full(SPEEDS.shape, 2000.0)
    result = smooth_power_curve(SPEEDS, values, turbulence_intensity=0.1)
    # sigma=1.5; the Gaussian integrates to 1, so 2000*1 = 2000
    assert value_at(result, 15.0) == pytest.approx(2000.0, rel=1e-6)


@pytest.mark.parametrize(
    "mean, expected",
    [
        # E[v_i] = 15-0 = 15; 100*15 = 1500
        (0.0, 1500.0),
        # E[v_i] = 15-1 = 14; 100*14 = 1400
        (1.0, 1400.0),
    ],
)
def test_linear_power_curve(mean, expected):
    result = smooth_power_curve(
        SPEEDS, 100.0 * SPEEDS, mean_gauss=mean, turbulence_intensity=0.1
    )
    assert value_at(result, 15.0) == pytest.approx(expected, rel=1e-6)


def test_staffell_pfenninger_uses_published_standard_deviation():
    result = smooth_power_curve(
        SPEEDS,
        spike_curve(),
        standard_deviation_method="Staffell_Pfenninger",
    )
    # Published relation: sigma = 0.6 + 0.2*v = 0.6 + 0.2*10 = 2.6
    # 0.5*1000*0.39894228/2.6 = 76.71967
    assert value_at(result, 10.0) == pytest.approx(76.71967, rel=1e-5)


# LOOKS WRONG: Staffell_Pfenninger is given as sigma = 0.6*0.2*v_std, I would expect sigma = 0.6 + 0.2*v_std (m/s), as I recall the cited paper; the test above uses the sum.
# LOOKS WRONG: the keyword is documented as "turbulence intensity", I would expect "turbulence_intensity", since a Python keyword written directly cannot contain a space.
# LOOKS WRONG: Staffell and Pfenninger is dated 2005, I would expect 2016, the year of their Energy paper on bias-corrected reanalysis.
# LOOKS WRONG: Nørgaard and Holttinen is dated both 2004 (conference date) and 2000, I would expect a single year, 2004, matching the conference date.
# NOT SETTLED: P(v_i) beyond the tabulated speeds is undefined; should it be zero, or hold the end value, especially above the last speed of a curve that ends at rated power?
