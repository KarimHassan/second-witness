import numpy as np
import pytest

from gstools.tools.geometric import pos2latlon

# Axes follow the usual geocentric convention for geographic coordinates:
# z points to the north pole, x to (lat 0, lon 0), y to (lat 0, lon 90 E).
# The angle unit is not documented, so angles are expressed as multiples of a
# quarter turn, which may be 90 (degrees) or pi/2 (radians).


def _pos(x, y, z):
    return [
        np.array(x, dtype=float),
        np.array(y, dtype=float),
        np.array(z, dtype=float),
    ]


def _quarter_turn():
    lat_pole = pos2latlon(_pos([0.0], [0.0], [1.0]))[0][0]
    for quarter in (90.0, np.pi / 2):
        if np.isclose(lat_pole, quarter):
            return quarter
    pytest.fail(f"north pole latitude is neither 90 nor pi/2: {lat_pole}")


def test_north_pole_latitude_is_a_quarter_turn():
    quarter = _quarter_turn()
    res = pos2latlon(_pos([0.0], [0.0], [1.0]))
    # z = 1 is the north pole: lat = +1 quarter turn
    np.testing.assert_allclose(res[0], [quarter])


def test_south_pole_latitude():
    quarter = _quarter_turn()
    res = pos2latlon(_pos([0.0], [0.0], [-1.0]))
    # z = -1 is the south pole: lat = -1 quarter turn
    np.testing.assert_allclose(res[0], [-quarter])


def test_equator_points():
    quarter = _quarter_turn()
    res = pos2latlon(_pos([1.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 0.0]))
    # all have z = 0, so lat = 0
    np.testing.assert_allclose(res[0], [0.0, 0.0, 0.0], atol=1e-10)
    # +x: lon 0; +y: lon +1 quarter; -y: lon -1 quarter
    np.testing.assert_allclose(res[1], [0.0, quarter, -quarter], atol=1e-10)


def test_general_points():
    quarter = _quarter_turn()
    # point A: lat 30, lon 60
    #   x = cos30*cos60 = sqrt(3)/4
    #   y = cos30*sin60 = 3/4
    #   z = sin30 = 1/2
    # point B: lat -45, lon -120
    #   x = cos45*cos(-120) = -sqrt(2)/4
    #   y = cos45*sin(-120) = -sqrt(6)/4
    #   z = sin(-45) = -sqrt(2)/2
    pos = _pos(
        [np.sqrt(3) / 4, -np.sqrt(2) / 4],
        [3 / 4, -np.sqrt(6) / 4],
        [1 / 2, -np.sqrt(2) / 2],
    )
    res = pos2latlon(pos)
    # lat: 30 = quarter/3, -45 = -quarter/2
    np.testing.assert_allclose(res[0], [quarter / 3, -quarter / 2])
    # lon: 60 = 2*quarter/3, -120 = -4*quarter/3
    np.testing.assert_allclose(res[1], [2 * quarter / 3, -4 * quarter / 3])


@pytest.mark.parametrize("radius", [0.5, 2.0, 6371.0])
def test_radius(radius):
    quarter = _quarter_turn()
    # lat 30, lon 60 on a sphere of the given radius:
    # (x, y, z) = radius * (sqrt(3)/4, 3/4, 1/2)
    pos = _pos(
        [radius * np.sqrt(3) / 4], [radius * 3 / 4], [radius * 1 / 2]
    )
    res = pos2latlon(pos, radius=radius)
    # lat 30 = quarter/3, lon 60 = 2*quarter/3
    np.testing.assert_allclose(res[0], [quarter / 3])
    np.testing.assert_allclose(res[1], [2 * quarter / 3])


def test_output_shape_without_time():
    res = pos2latlon(_pos([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]))
    # two coordinates (lat, lon) for three points
    assert isinstance(res, np.ndarray)
    assert res.shape == (2, 3)


def test_default_dtype_is_double():
    res = pos2latlon(_pos([1.0], [0.0], [0.0]))
    assert res.dtype == np.double


def test_requested_dtype():
    res = pos2latlon(_pos([1.0], [0.0], [0.0]), dtype=np.float32)
    assert res.dtype == np.float32


def test_temporal_default_time_scale_keeps_time():
    quarter = _quarter_turn()
    pos = _pos([1.0, 0.0], [0.0, 1.0], [0.0, 0.0])
    pos.append(np.array([3.0, 7.5]))
    res = pos2latlon(pos, temporal=True)
    # (lat, lon, time) for two points
    assert res.shape == (3, 2)
    np.testing.assert_allclose(res[0], [0.0, 0.0], atol=1e-10)
    # +x: lon 0; +y: lon 1 quarter turn
    np.testing.assert_allclose(res[1], [0.0, quarter], atol=1e-10)
    # time_scale = 1: time * 1 = time / 1 = time
    np.testing.assert_allclose(res[2], [3.0, 7.5])


def test_time_scale_does_not_change_spatial_coordinates():
    quarter = _quarter_turn()
    pos = _pos([np.sqrt(3) / 4], [3 / 4], [1 / 2])
    pos.append(np.array([0.0]))
    res = pos2latlon(pos, temporal=True, time_scale=4.0)
    # lat 30 = quarter/3, lon 60 = 2*quarter/3
    np.testing.assert_allclose(res[0], [quarter / 3])
    np.testing.assert_allclose(res[1], [2 * quarter / 3])
    # zero time stays zero under any scaling
    np.testing.assert_allclose(res[2], [0.0], atol=1e-12)


# LOOKS WRONG: "Returns ... the 3D position array", expected a lat-lon array with 2 rows (3 with time), since the function converts 3D positions to lat-lon.
# LOOKS WRONG: pos holds "points on a unit-sphere", expected points on a sphere of the given radius, since a radius parameter is offered.
# LOOKS WRONG: dtype "Default: None" with the type inferred from the input, expected np.double, which the signature gives.
# LOOKS WRONG: the time axis is appended "if `time=True`", expected `temporal=True`, since there is no `time` parameter.
# NOT SETTLED: the angle unit of the returned lat-lon is not stated; are they in degrees or radians?
# NOT SETTLED: the direction of time_scale is not stated; is the returned time the input time divided by time_scale or multiplied by it?
