import numpy as np
import pytest

import gstools as gs
from gstools.variogram.variogram import vario_estimate

X = np.array([0.0, 1.0, 2.0, 3.0])
Z = np.array([1.0, 3.0, 2.0, 6.0])
EDGES = np.array([0.5, 1.5, 2.5, 3.5])
CENTERS = np.array([1.0, 2.0, 3.0])  # (0.5+1.5)/2, (1.5+2.5)/2, (2.5+3.5)/2
COUNTS = np.array([3, 2, 1])  # pairs at lag 1, 2, 3 among 4 equidistant points
GAMMA = np.array(
    [
        3.5,  # (2^2 + 1^2 + 4^2) / (2*3) = 21/6
        2.5,  # (1^2 + 3^2) / (2*2) = 10/4
        12.5,  # 5^2 / (2*1)
    ]
)


def test_matheron_values_centers_and_counts():
    centers, gamma, counts = vario_estimate(
        (X,), Z, EDGES, return_counts=True
    )
    np.testing.assert_allclose(centers, CENTERS)
    np.testing.assert_allclose(gamma, GAMMA)
    np.testing.assert_array_equal(counts, COUNTS)


def test_default_return_is_two_values():
    result = vario_estimate((X,), Z, EDGES)
    assert len(result) == 2
    np.testing.assert_allclose(result[1], GAMMA)


def test_bins_are_closed_left_open_right():
    centers, gamma, counts = vario_estimate(
        (X,), Z, [1.0, 2.0, 3.0], return_counts=True
    )
    np.testing.assert_allclose(centers, [1.5, 2.5])  # midpoints
    # [1, 2) holds lag 1, [2, 3) holds lag 2, lag 3 is excluded
    np.testing.assert_allclose(gamma, [3.5, 2.5])
    np.testing.assert_array_equal(counts, [3, 2])


def test_cressie_values():
    _, gamma = vario_estimate((X,), Z, EDGES, estimator="cressie")
    expected = [
        # N=3: 0.5*((sqrt2+1+2)/3)^4 / (0.457+0.494/3+0.045/9) ~ 3.7399
        0.5 * ((np.sqrt(2) + 1 + 2) / 3) ** 4 / (0.457 + 0.494 / 3 + 0.045 / 9),
        # N=2: 0.5*((1+sqrt3)/2)^4 / (0.457+0.494/2+0.045/4) ~ 2.4341
        0.5 * ((1 + np.sqrt(3)) / 2) ** 4 / (0.457 + 0.494 / 2 + 0.045 / 4),
        # N=1: 0.5*sqrt5^4 / (0.457+0.494+0.045) = 12.5/0.996 ~ 12.5502
        12.5 / 0.996,
    ]
    np.testing.assert_allclose(gamma, expected)


def test_point_order_does_not_matter():
    order = [2, 0, 3, 1]
    _, gamma = vario_estimate((X[order],), Z[order], EDGES)
    np.testing.assert_allclose(gamma, GAMMA)


def test_2d_isotropic_euclidean_distance():
    pos = ([0.0, 3.0], [0.0, 4.0])
    _, gamma, counts = vario_estimate(
        pos, [1.0, 5.0], [4.5, 5.5], return_counts=True
    )
    np.testing.assert_allclose(gamma, [8.0])  # distance 5; 4^2 / 2
    np.testing.assert_array_equal(counts, [1])


def test_multiple_fields_are_used_together():
    second = 2 * Z
    _, gamma = vario_estimate((X,), [Z, second], EDGES)
    # same pair numbers per field: (g + 4g) / 2 = 2.5 g
    np.testing.assert_allclose(gamma, 2.5 * GAMMA)


@pytest.mark.parametrize("missing, kwargs", [(np.nan, {}), (-999.0, {"no_data": -999.0})])
def test_missing_values_are_ignored(missing, kwargs):
    x = np.append(X, 4.0)
    z = np.append(Z, missing)
    _, gamma, counts = vario_estimate(
        (x,), z, EDGES, return_counts=True, **kwargs
    )
    np.testing.assert_allclose(gamma, GAMMA)
    np.testing.assert_array_equal(counts, COUNTS)


def test_mask_argument_deselects_data():
    x = np.append(X, 4.0)
    z = np.append(Z, 100.0)
    mask = [False, False, False, False, True]
    _, gamma, counts = vario_estimate(
        (x,), z, EDGES, mask=mask, return_counts=True
    )
    np.testing.assert_allclose(gamma, GAMMA)
    np.testing.assert_array_equal(counts, COUNTS)


def test_masked_array_field():
    x = np.append(X, 4.0)
    z = np.ma.array(np.append(Z, 100.0), mask=[0, 0, 0, 0, 1])
    _, gamma = vario_estimate((x,), z, EDGES)
    np.testing.assert_allclose(gamma, GAMMA)


def test_structured_matches_unstructured():
    x = np.array([0.0, 1.0, 2.5])
    y = np.array([0.0, 2.0])
    field = np.array([[1.0, 4.0], [2.0, 8.0], [7.0, 3.0]])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    edges = [0.0, 1.7, 2.6, 4.0]
    res_s = vario_estimate(
        (x, y), field, edges, mesh_type="structured", return_counts=True
    )
    res_u = vario_estimate(
        (xx.ravel(), yy.ravel()), field.ravel(), edges, return_counts=True
    )
    for a, b in zip(res_s, res_u):
        np.testing.assert_allclose(a, b)


POS2 = ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
Z2 = [0.0, 2.0, 5.0]


def test_multiple_directions_are_stacked():
    centers, gamma, counts = vario_estimate(
        POS2,
        Z2,
        [0.5, 1.2],
        direction=[[1.0, 0.0], [0.0, 1.0]],
        return_counts=True,
    )
    assert centers.shape == (1,)
    assert gamma.shape == (2, 1)
    np.testing.assert_allclose(gamma, [[2.0], [12.5]])  # 2^2/2, 5^2/2
    np.testing.assert_array_equal(counts, [[1], [1]])


@pytest.mark.parametrize(
    "angle, expected",
    [(0.0, 2.0), (np.pi / 2, 12.5)],  # x pair: 2^2/2; y pair: 5^2/2
)
def test_2d_angle_is_azimuth_from_x(angle, expected):
    _, gamma = vario_estimate(POS2, Z2, [0.5, 1.2], angles=[angle])
    assert gamma.shape == (1,)
    np.testing.assert_allclose(gamma, [expected])


@pytest.mark.parametrize(
    "angles, expected",
    [
        ([0.0, np.pi / 2], 2.0),  # x axis: 2^2/2
        ([np.pi / 2, np.pi / 2], 8.0),  # y axis: 4^2/2
        ([0.0, 0.0], 18.0),  # z axis: 6^2/2
    ],
)
def test_3d_angles_azimuth_and_inclination(angles, expected):
    pos = ([0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])
    _, gamma, counts = vario_estimate(
        pos, [0.0, 2.0, 4.0, 6.0], [0.5, 1.2], angles=angles, return_counts=True
    )
    np.testing.assert_allclose(gamma, [expected])
    np.testing.assert_array_equal(counts, [1])


@pytest.mark.parametrize(
    "tol, expected, number",
    [
        (np.pi / 8, 2.0, 1),  # 30 deg pair outside 22.5 deg: 2^2/2
        (np.deg2rad(40), 26.0, 2),  # both: (2^2 + 10^2) / (2*2)
    ],
)
def test_angle_tolerance(tol, expected, number):
    pos = (
        [0.0, 1.0, np.cos(np.pi / 6)],
        [0.0, 0.0, np.sin(np.pi / 6)],
    )
    _, gamma, counts = vario_estimate(
        pos,
        [0.0, 2.0, 10.0],
        [0.9, 1.1],
        direction=[[1.0, 0.0]],
        angles_tol=tol,
        return_counts=True,
    )
    np.testing.assert_allclose(gamma, [expected])
    np.testing.assert_array_equal(counts, [number])


@pytest.mark.parametrize(
    "bandwidth, expected, number",
    [
        (None, 17.0, 2),  # (2^2 + 8^2) / (2*2)
        (1.0, 2.0, 1),  # pair offset by 3 is cut: 2^2/2
    ],
)
def test_bandwidth_truncates_search_band(bandwidth, expected, number):
    pos = ([0.0, 10.0, 10.0], [0.0, 0.0, 3.0])
    _, gamma, counts = vario_estimate(
        pos,
        [0.0, 2.0, 8.0],
        [9.0, 11.0],
        direction=[[1.0, 0.0]],
        angles_tol=np.pi / 4,
        bandwidth=bandwidth,
        return_counts=True,
    )
    np.testing.assert_allclose(gamma, [expected])
    np.testing.assert_array_equal(counts, [number])


def test_latlon_with_direction_raises():
    with pytest.raises(ValueError):
        vario_estimate(
            ([0.0, 1.0], [0.0, 1.0]),
            [1.0, 2.0],
            [0.0, 3.2],
            latlon=True,
            direction=[[1.0, 0.0]],
        )


@pytest.mark.parametrize("scale", [gs.KM_SCALE, gs.DEGREE_SCALE])
def test_latlon_geo_scale_sets_bin_unit(scale):
    pos = ([0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 2.0, 3.0])
    # one bin covering every great-circle distance (at most pi radians)
    centers, gamma, counts = vario_estimate(
        pos,
        Z,
        np.array([0.0, 3.2]) * scale,
        latlon=True,
        geo_scale=scale,
        return_counts=True,
    )
    np.testing.assert_allclose(centers, [1.6 * scale])  # (0 + 3.2)/2 * scale
    # squares: 4+1+25+1+9+16 = 56; 56 / (2*6)
    np.testing.assert_allclose(gamma, [56 / 12])
    np.testing.assert_array_equal(counts, [6])


@pytest.mark.parametrize("key", ["trend", "mean"])
def test_callable_trend_and_mean_are_removed(key):
    def drift(x):
        return 10.0 * x + 2.0

    _, gamma = vario_estimate((X,), Z + drift(X), EDGES, **{key: drift})
    np.testing.assert_allclose(gamma, GAMMA)


def test_constant_mean_does_not_change_variogram():
    _, gamma = vario_estimate((X,), Z, EDGES, mean=7.0)
    np.testing.assert_allclose(gamma, GAMMA)


def test_lognormal_normalizer_is_applied():
    _, gamma = vario_estimate(
        (X,), np.exp(Z), EDGES, normalizer=gs.normalizer.LogNormal
    )
    np.testing.assert_allclose(gamma, GAMMA)


def test_fit_normalizer_returns_normalizer():
    result = vario_estimate(
        (X,), Z, EDGES, normalizer=gs.normalizer.BoxCox, fit_normalizer=True
    )
    assert len(result) == 3
    assert isinstance(result[2], gs.normalizer.BoxCox)


def test_standard_bins_options_are_forwarded():
    pos = ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 2.0, 1.0, 3.0, 0.0, 2.0])
    field = [1.0, 3.0, 2.0, 6.0, 4.0, 5.0]
    centers, gamma = vario_estimate(pos, field, bin_no=3, max_dist=6.0)
    assert centers.shape == (3,)
    assert gamma.shape == (3,)
    assert np.all((centers > 0) & (centers < 6.0))


def test_sampling_size_and_seed():
    x = np.arange(20.0)
    z = x**2
    kwargs = dict(sampling_size=5, sampling_seed=42, return_counts=True)
    first = vario_estimate((x,), z, [0.0, 100.0], **kwargs)
    second = vario_estimate((x,), z, [0.0, 100.0], **kwargs)
    np.testing.assert_array_equal(first[2], [10])  # 5*4/2 pairs
    np.testing.assert_allclose(first[1], second[1])


# LOOKS WRONG: `return_counts` is said to give "the number of data points" per lag, I would expect "the number of point pairs" as in the Returns section, because N(r_k) counts pairs.
# LOOKS WRONG: `latlon` says bin edges "need to be given in radians", I would expect "in the unit set by geo_scale (radians by default)", because `geo_scale` allows km or degrees.

# NOT SETTLED: the meaning of `bandwidth`; is it the maximum perpendicular distance from the direction axis (half-width) or the full width of the search band?
# NOT SETTLED: the latlon input convention; are `pos` values given in degrees or radians, and in the order (latitude, longitude)?
