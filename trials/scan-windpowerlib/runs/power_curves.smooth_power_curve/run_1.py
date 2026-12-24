import numpy as np
import pytest

from windpowerlib.power_curves import smooth_power_curve


def _grid(step=0.5):
    return np.arange(int(round(30 / step)) + 1) * step


def _spike(step=0.5):
    """Power curve that is 1e6 W at 10 m/s and zero at every other grid point."""
    speeds = _grid(step)
    values = np.where(np.isclose(speeds, 10.0), 1e6, 0.0)
    return speeds, values


def _value_at(result, wind_speed):
    speeds = np.asarray(result["wind_speed"], dtype=float)
    values = np.asarray(result["value"], dtype=float)
    mask = np.isclose(speeds, wind_speed)
    assert mask.sum() == 1
    return values[mask][0]


def test_turbulence_intensity_single_point_at_centre():
    speeds, values = _spike()
    result = smooth_power_curve(speeds, values, turbulence_intensity=0.1)
    # sigma = 10 * 0.1 = 1; 0.5 * 1e6 * 0.3989422804 / 1 = 199471.1402
    assert _value_at(result, 10.0) == pytest.approx(199471.1402, rel=1e-5)


def test_turbulence_intensity_sigma_scales_with_standard_wind_speed():
    speeds, values = _spike()
    result = smooth_power_curve(speeds, values, turbulence_intensity=0.1)
    # v_std = 8: sigma = 0.8, distance -2
    # 0.5 * 1e6 * 0.3989422804 / 0.8 * exp(-4 / 1.28) = 10955.19
    assert _value_at(result, 8.0) == pytest.approx(10955.19, rel=1e-5)
    # v_std = 12.5: sigma = 1.25, distance 2.5
    # 0.5 * 1e6 * 0.3989422804 / 1.25 * exp(-2) = 21596.39
    assert _value_at(result, 12.5) == pytest.approx(21596.39, rel=1e-5)


def test_mean_gauss_shifts_with_documented_sign():
    speeds, values = _spike()
    result = smooth_power_curve(
        speeds, values, mean_gauss=1.0, turbulence_intensity=0.1
    )
    # v_std = 11: 11 - 10 - 1 = 0, sigma = 1.1
    # 0.5 * 1e6 * 0.3989422804 / 1.1 = 181337.40
    assert _value_at(result, 11.0) == pytest.approx(181337.40, rel=1e-5)
    # v_std = 9: 9 - 10 - 1 = -2, sigma = 0.9
    # 0.5 * 1e6 * 0.3989422804 / 0.9 * exp(-4 / 1.62) = 18763.14
    assert _value_at(result, 9.0) == pytest.approx(18763.14, rel=1e-5)


def test_block_width_is_used_as_interval_length():
    speeds, values = _spike(step=1.0)
    result = smooth_power_curve(
        speeds, values, block_width=1.0, turbulence_intensity=0.2
    )
    # sigma = 10 * 0.2 = 2; 1.0 * 1e6 * 0.3989422804 / 2 = 199471.14
    assert _value_at(result, 10.0) == pytest.approx(199471.14, rel=1e-5)


def test_wind_speed_range_limits_the_sum():
    speeds, values = _spike()
    result = smooth_power_curve(
        speeds, values, wind_speed_range=2.0, turbulence_intensity=0.2
    )
    # v_std = 15: the only nonzero point is 5 m/s away, outside the range -> 0
    assert _value_at(result, 15.0) == pytest.approx(0.0, abs=1e-6)
    # v_std = 11: sigma = 2.2, distance 1, inside the range
    # 0.5 * 1e6 * 0.3989422804 / 2.2 * exp(-1 / 9.68) = 81769.67
    assert _value_at(result, 11.0) == pytest.approx(81769.67, rel=1e-5)


def test_constant_curve_is_preserved_away_from_edges():
    speeds = _grid()
    values = np.full(speeds.shape, 1e6)
    result = smooth_power_curve(speeds, values, turbulence_intensity=0.1)
    # sum(0.5 * gauss) = 1 for sigma = 1, so 1e6 * 1 = 1e6
    assert _value_at(result, 10.0) == pytest.approx(1e6, rel=1e-6)


def test_linear_curve_returns_value_at_shifted_mean():
    speeds = _grid()
    values = 1000.0 * speeds
    centred = smooth_power_curve(speeds, values, turbulence_intensity=0.1)
    shifted = smooth_power_curve(
        speeds, values, mean_gauss=1.0, turbulence_intensity=0.1
    )
    # weights centred on v_i = 10: 1000 * 10 = 10000
    assert _value_at(centred, 10.0) == pytest.approx(10000.0, rel=1e-6)
    # weights centred on v_i = v_std - mu = 9: 1000 * 9 = 9000
    assert _value_at(shifted, 10.0) == pytest.approx(9000.0, rel=1e-6)


def test_staffell_pfenninger_standard_deviation():
    # Uses sigma = 0.6 + 0.2 * v_std, as I recall it from the cited paper.
    # This deliberately differs from the product printed in the docstring.
    speeds, values = _spike()
    result = smooth_power_curve(
        speeds, values, standard_deviation_method="Staffell_Pfenninger"
    )
    # v_std = 10: sigma = 2.6; 0.5 * 1e6 * 0.3989422804 / 2.6 = 76719.67
    assert _value_at(result, 10.0) == pytest.approx(76719.67, rel=1e-5)
    # v_std = 15: sigma = 3.6, distance 5
    # 0.5 * 1e6 * 0.3989422804 / 3.6 * exp(-25 / 25.92) = 21120.19
    assert _value_at(result, 15.0) == pytest.approx(21120.19, rel=1e-5)


# LOOKS WRONG: Staffell_Pfenninger is given as sigma = 0.6 * 0.2 * v_std, I would expect sigma = 0.6 + 0.2 * v_std, because that is the paper's formula as I recall it (please check the source).
# LOOKS WRONG: Staffell and Pfenninger is dated 2005, I would expect 2016, because that is when the paper of this title appeared in Energy, as I recall it.
# LOOKS WRONG: the optional parameter is named "turbulence intensity", I would expect "turbulence_intensity", because a name with a space cannot be written as an ordinary keyword argument.
# LOOKS WRONG: Nørgaard and Holttinen is dated both 1.–2.3.2004 and 2000, I would expect one consistent year (2004), because a paper's date should match its conference.

# NOT SETTLED: P(v_i) between or beyond the supplied points is undefined, so should it be interpolated linearly, and set to zero outside the curve?
