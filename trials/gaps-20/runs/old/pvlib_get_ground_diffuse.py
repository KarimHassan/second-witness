import numpy as np
import pytest

from pvlib.irradiance import get_ground_diffuse


SURFACE_TYPES = [
    'urban', 'grass', 'fresh grass', 'snow', 'fresh snow', 'asphalt',
    'concrete', 'aluminum', 'copper', 'fresh steel', 'dirty steel', 'sea',
]


def test_horizontal_surface_receives_no_ground_diffuse():
    # 1000 * 0.25 * (1 - cos 0) / 2 = 250 * 0 = 0
    assert get_ground_diffuse(0, 1000) == pytest.approx(0.0, abs=1e-12)


def test_vertical_surface_default_albedo():
    # 1000 * 0.25 * (1 - cos 90) / 2 = 250 * 0.5 = 125
    assert get_ground_diffuse(90, 1000) == pytest.approx(125.0)


def test_downward_facing_surface():
    # 1000 * 0.25 * (1 - cos 180) / 2 = 250 * 1 = 250
    assert get_ground_diffuse(180, 1000) == pytest.approx(250.0)


def test_tilt_30_degrees():
    # 1000 * 0.25 * (1 - 0.8660254037844386) / 2
    # = 250 * 0.0669872981077807 = 16.746824526945175
    assert get_ground_diffuse(30, 1000) == pytest.approx(16.746824526945175)


def test_tilt_45_degrees_custom_albedo():
    # 800 * 0.2 * (1 - 0.7071067811865476) / 2
    # = 160 * 0.1464466094067262 = 23.431457505076192
    result = get_ground_diffuse(45, 800, albedo=0.2)
    assert result == pytest.approx(23.431457505076192)


def test_tilt_60_degrees():
    # 600 * 0.4 * (1 - 0.5) / 2 = 240 * 0.25 = 60
    assert get_ground_diffuse(60, 600, albedo=0.4) == pytest.approx(60.0)


def test_tilt_beyond_vertical():
    # 500 * 0.6 * (1 - (-0.5)) / 2 = 300 * 0.75 = 225
    assert get_ground_diffuse(120, 500, albedo=0.6) == pytest.approx(225.0)


def test_zero_albedo_gives_zero():
    # 900 * 0 * (1 - cos 90) / 2 = 0
    assert get_ground_diffuse(90, 900, albedo=0) == pytest.approx(0.0)


def test_unit_albedo():
    # 900 * 1 * (1 - cos 90) / 2 = 450
    assert get_ground_diffuse(90, 900, albedo=1) == pytest.approx(450.0)


def test_zero_ghi_gives_zero():
    # 0 * 0.25 * (1 - cos 45) / 2 = 0
    assert get_ground_diffuse(45, 0) == pytest.approx(0.0)


def test_array_tilt():
    # 1000 * 0.25 * [0, 0.25, 0.5, 1] = [0, 62.5, 125, 250]
    result = get_ground_diffuse(np.array([0.0, 60.0, 90.0, 180.0]), 1000.0)
    np.testing.assert_allclose(result, [0.0, 62.5, 125.0, 250.0], atol=1e-10)


def test_array_ghi_and_albedo():
    # tilt 90 gives factor 0.5
    # [100 * 0.1 * 0.5, 200 * 0.2 * 0.5, 400 * 0.5 * 0.5] = [5, 20, 100]
    result = get_ground_diffuse(90, np.array([100.0, 200.0, 400.0]),
                                albedo=np.array([0.1, 0.2, 0.5]))
    np.testing.assert_allclose(result, [5.0, 20.0, 100.0])


def test_nan_ghi_propagates():
    # NaN * 0.25 * 0.5 = NaN
    result = get_ground_diffuse(90, np.array([np.nan, 800.0]))
    assert np.isnan(result[0])
    # 800 * 0.25 * 0.5 = 100
    assert result[1] == pytest.approx(100.0)


@pytest.mark.parametrize('surface_type', SURFACE_TYPES)
def test_surface_type_overrides_albedo(surface_type):
    # the documented override means the albedo argument has no effect
    low = get_ground_diffuse(90, 1000, albedo=0.0, surface_type=surface_type)
    high = get_ground_diffuse(90, 1000, albedo=1.0, surface_type=surface_type)
    assert low == pytest.approx(high)


@pytest.mark.parametrize('surface_type', SURFACE_TYPES)
def test_surface_type_follows_equation(surface_type):
    # at 180 deg: 1000 * rho * 1, so rho = result / 1000 and 0 <= rho <= 1
    full = get_ground_diffuse(180, 1000, surface_type=surface_type)
    assert 0 <= full <= 1000
    # at 60 deg: 1000 * rho * 0.25 = full * 0.25
    result = get_ground_diffuse(60, 1000, surface_type=surface_type)
    assert result == pytest.approx(full * 0.25)


# NOT SETTLED: The albedo for each `surface_type` is only referred to in `SURFACE_ALBEDOS` and not given, so exact outputs are untested; what value should each of the 12 types have, according to the cited sources?
# NOT SETTLED: Small negative `ghi` (e.g. night-time sensor offset) gives a negative result under the literal equation; should it be returned as is or clipped to zero?
