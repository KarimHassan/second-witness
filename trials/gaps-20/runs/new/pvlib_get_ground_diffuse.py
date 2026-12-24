import numpy as np
import pytest

from pvlib.irradiance import get_ground_diffuse

SURFACE_TYPES = [
    "urban", "grass", "fresh grass", "snow", "fresh snow", "asphalt",
    "concrete", "aluminum", "copper", "fresh steel", "dirty steel", "sea",
]


def test_horizontal_surface_receives_no_ground_diffuse():
    # 1000 * 0.25 * (1 - cos 0) / 2 = 1000 * 0.25 * 0 = 0
    assert get_ground_diffuse(0, 1000) == pytest.approx(0.0, abs=1e-12)


def test_default_albedo_vertical_surface():
    # 1000 * 0.25 * (1 - cos 90) / 2 = 1000 * 0.25 * 0.5 = 125
    assert get_ground_diffuse(90, 1000) == pytest.approx(125.0)


def test_tilt_30_degrees():
    # 1000 * 0.25 * (1 - 0.8660254037844386) / 2
    # = 250 * 0.0669872981077807 = 16.746824526945175
    assert get_ground_diffuse(30, 1000) == pytest.approx(16.746824526945175)


def test_tilt_45_degrees_custom_albedo():
    # 800 * 0.2 * (1 - 0.7071067811865476) / 2
    # = 160 * 0.1464466094067262 = 23.431457505076196
    result = get_ground_diffuse(45, 800, albedo=0.2)
    assert result == pytest.approx(23.431457505076196)


def test_tilt_60_degrees():
    # 600 * 0.4 * (1 - 0.5) / 2 = 240 * 0.25 = 60
    assert get_ground_diffuse(60, 600, albedo=0.4) == pytest.approx(60.0)


def test_tilt_beyond_vertical():
    # 1000 * 0.3 * (1 - (-0.5)) / 2 = 300 * 0.75 = 225
    assert get_ground_diffuse(120, 1000, albedo=0.3) == pytest.approx(225.0)


def test_downward_facing_surface():
    # 900 * 0.5 * (1 - (-1)) / 2 = 450 * 1 = 450
    assert get_ground_diffuse(180, 900, albedo=0.5) == pytest.approx(450.0)


def test_zero_albedo():
    # 1000 * 0 * 0.5 = 0
    assert get_ground_diffuse(90, 1000, albedo=0) == pytest.approx(0.0)


def test_unit_albedo():
    # 1000 * 1 * 0.5 = 500
    assert get_ground_diffuse(90, 1000, albedo=1) == pytest.approx(500.0)


def test_array_tilt():
    # 1000 * 0.2 = 200; factors 0, 0.25, 0.5, 1 -> 0, 50, 100, 200
    tilt = np.array([0.0, 60.0, 90.0, 180.0])
    result = get_ground_diffuse(tilt, 1000, albedo=0.2)
    np.testing.assert_allclose(result, [0.0, 50.0, 100.0, 200.0], atol=1e-10)


def test_array_ghi():
    # ghi * 0.2 * 0.5 = ghi * 0.1 -> 0, 25, 100
    ghi = np.array([0.0, 250.0, 1000.0])
    result = get_ground_diffuse(90, ghi, albedo=0.2)
    np.testing.assert_allclose(result, [0.0, 25.0, 100.0], atol=1e-10)


def test_array_albedo():
    # 1000 * albedo * 0.5 -> 50, 200, 400
    albedo = np.array([0.1, 0.4, 0.8])
    result = get_ground_diffuse(90, 1000, albedo=albedo)
    np.testing.assert_allclose(result, [50.0, 200.0, 400.0])


def test_elementwise_arrays():
    # 400 * 0.2 * 0.25 = 20
    # 800 * 0.5 * 0.5 = 200
    result = get_ground_diffuse(
        np.array([60.0, 90.0]),
        np.array([400.0, 800.0]),
        albedo=np.array([0.2, 0.5]),
    )
    np.testing.assert_allclose(result, [20.0, 200.0])


@pytest.mark.parametrize("surface_type", SURFACE_TYPES)
def test_surface_type_overrides_albedo(surface_type):
    # surface_type replaces albedo, so the albedo argument has no effect
    low = get_ground_diffuse(90, 1000, albedo=0.0, surface_type=surface_type)
    high = get_ground_diffuse(90, 1000, albedo=1.0, surface_type=surface_type)
    assert low == pytest.approx(high)


@pytest.mark.parametrize("surface_type", SURFACE_TYPES)
def test_surface_type_follows_equation(surface_type):
    # at 180 deg: 1000 * rho * 1, so rho = result / 1000, with 0 <= rho <= 1
    rho = get_ground_diffuse(180, 1000, surface_type=surface_type) / 1000
    assert 0 <= rho <= 1
    # at 60 deg: 600 * rho * 0.25 = 150 * rho
    result = get_ground_diffuse(60, 600, surface_type=surface_type)
    assert result == pytest.approx(150 * rho)


def test_fresh_snow_reflects_more_than_fresh_grass():
    # equal ghi and tilt, so the result is ordered by albedo (snow > vegetation)
    snow = get_ground_diffuse(90, 1000, surface_type="fresh snow")
    grass = get_ground_diffuse(90, 1000, surface_type="fresh grass")
    assert snow > grass
