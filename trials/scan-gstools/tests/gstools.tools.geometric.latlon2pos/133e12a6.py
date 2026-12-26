import numpy as np
import pytest

from gstools.tools.geometric import latlon2pos

# Axis orientation is not documented, so positions are checked only through
# quantities that are unchanged by rotating or reflecting the axes.

LAT = np.array([0.0, 0.0, 0.0, 90.0, -90.0, 45.0, -30.0])
LON = np.array([0.0, 90.0, 180.0, 0.0, 0.0, 60.0, -120.0])


def _expected_dots(lat, lon, radius):
    # p_i . p_j = r^2 * cos(central angle), spherical law of cosines:
    # cos(c) = sin(a_i) sin(a_j) + cos(a_i) cos(a_j) cos(o_i - o_j)
    a = np.radians(lat)
    o = np.radians(lon)
    return radius**2 * (
        np.outer(np.sin(a), np.sin(a))
        + np.outer(np.cos(a), np.cos(a)) * np.cos(o[:, None] - o[None, :])
    )


def test_output_is_array_with_three_rows():
    pos = latlon2pos([LAT, LON])
    assert isinstance(pos, np.ndarray)
    assert pos.shape == (3, 7)  # (x, y, z) for each of 7 points


@pytest.mark.parametrize("radius", [1.0, 2.5, 6371.0])
def test_points_lie_on_sphere_of_given_radius(radius):
    pos = latlon2pos([LAT, LON], radius=radius)
    # every point is at distance `radius` from the centre
    np.testing.assert_allclose(np.linalg.norm(pos, axis=0), radius, rtol=1e-12)


def test_default_radius_is_one():
    pos = latlon2pos([LAT, LON])
    np.testing.assert_allclose(np.linalg.norm(pos, axis=0), 1.0, rtol=1e-12)


@pytest.mark.parametrize("radius", [1.0, 6371.0])
def test_angles_between_points_match_spherical_geometry(radius):
    pos = latlon2pos([LAT, LON], radius=radius)
    np.testing.assert_allclose(
        pos.T @ pos,
        _expected_dots(LAT, LON, radius),
        rtol=0,
        atol=1e-12 * radius**2,
    )


def test_known_chord_lengths():
    lat = np.array([0.0, 0.0, 0.0, 90.0, 60.0, 60.0])
    lon = np.array([0.0, 90.0, 180.0, 0.0, 0.0, 180.0])
    pos = latlon2pos([lat, lon], radius=2.0)

    def dist(i, j):
        return np.linalg.norm(pos[:, i] - pos[:, j])

    # quarter circle on the equator: 2 * r * sin(90/2) = 2 * sqrt(2)
    assert dist(0, 1) == pytest.approx(2.0 * np.sqrt(2.0))
    # antipodes on the equator: 2 * r = 4
    assert dist(0, 2) == pytest.approx(4.0)
    # equator to north pole: 90 degrees, 2 * sqrt(2)
    assert dist(0, 3) == pytest.approx(2.0 * np.sqrt(2.0))
    # (60N, 0E) to (60N, 180E) over the pole: 60 degrees, 2 * r * sin(30) = 2
    assert dist(4, 5) == pytest.approx(2.0)


def test_longitude_is_irrelevant_at_poles():
    lat = np.array([90.0, 90.0, -90.0, -90.0])
    lon = np.array([0.0, 137.0, 0.0, -45.0])
    pos = latlon2pos([lat, lon])
    np.testing.assert_allclose(pos[:, 0], pos[:, 1], atol=1e-12)
    np.testing.assert_allclose(pos[:, 2], pos[:, 3], atol=1e-12)
    # north and south pole are antipodal: p_n = -p_s
    np.testing.assert_allclose(pos[:, 0], -pos[:, 2], atol=1e-12)


def test_longitude_is_periodic_in_360_degrees():
    lat = np.array([10.0, -55.0])
    pos_a = latlon2pos([lat, np.array([-170.0, 20.0])])
    # -170 + 360 = 190, 20 - 360 = -340
    pos_b = latlon2pos([lat, np.array([190.0, -340.0])])
    np.testing.assert_allclose(pos_a, pos_b, atol=1e-12)


def test_default_dtype_is_double():
    pos = latlon2pos([LAT, LON])
    assert pos.dtype == np.double


def test_requested_dtype_is_used():
    pos = latlon2pos([LAT, LON], dtype=np.float32)
    assert pos.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(pos, axis=0), 1.0, rtol=1e-6)


def test_temporal_appends_time_row():
    time = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    pos = latlon2pos([LAT, LON, time], radius=3.0, temporal=True)
    assert pos.shape == (4, 7)  # (x, y, z, t)
    np.testing.assert_allclose(pos[:3], latlon2pos([LAT, LON], radius=3.0))
    # default time_scale 1: t * 1 = t / 1 = t, independent of radius
    np.testing.assert_allclose(pos[3], time)


def test_time_scale_scales_only_the_time_axis_linearly():
    lat = np.array([10.0, 20.0, 30.0])
    lon = np.array([40.0, 50.0, 60.0])
    time = np.array([0.0, 1.0, 2.0])
    pos = latlon2pos([lat, lon, time], temporal=True, time_scale=4.0)
    np.testing.assert_allclose(pos[:3], latlon2pos([lat, lon]))
    # a scaled axis keeps 0 at 0, and t = 2 maps to twice the value of t = 1
    assert pos[3, 0] == pytest.approx(0.0)
    assert pos[3, 1] != pytest.approx(0.0)
    assert pos[3, 2] == pytest.approx(2.0 * pos[3, 1])


# LOOKS WRONG: dtype is documented as "Default: None" with inferred type, I would expect "Default: np.double", because the signature says dtype=np.double.
# LOOKS WRONG: the latlon entry refers to `time=True`, I would expect `temporal=True`, because the signature has no `time` parameter.
# LOOKS WRONG: the result is described as a "3D position", I would expect "3D, or 4D with temporal=True", because an appended time axis adds a dimension beyond the three spatial ones.

# NOT SETTLED: the Cartesian axis convention is not given; which axes point to the north pole and to (lat 0, lon 0), and what is the handedness?
# NOT SETTLED: time_scale is only called a "scaling factor"; is the output time t * time_scale or t / time_scale?
