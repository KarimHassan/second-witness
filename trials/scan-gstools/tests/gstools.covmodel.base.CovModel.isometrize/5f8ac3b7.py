import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gau(CovModel):
    """Minimal concrete model for testing the base class."""

    def cor(self, h):
        return np.exp(-(h**2))


def iso(model, pos, dim):
    return np.asarray(model.isometrize(pos), dtype=float).reshape(dim, -1)


def dist(points, i, j):
    return np.linalg.norm(points[:, i] - points[:, j])


def test_isotropic_1d_is_unchanged():
    model = Gau(dim=1, len_scale=7.0)
    result = iso(model, [[-2.0, 0.0, 5.0]], 1)
    # one dimension has no anisotropy or rotation; len_scale is not a coordinate change
    np.testing.assert_allclose(result, [[-2.0, 0.0, 5.0]])


@pytest.mark.parametrize("dim", [2, 3])
def test_isotropic_unrotated_is_unchanged(dim):
    model = Gau(dim=dim, len_scale=7.0)
    pos = np.arange(1.0, 1.0 + 4 * dim).reshape(dim, 4)
    np.testing.assert_allclose(iso(model, pos, dim), pos)


def test_anisotropy_2d():
    model = Gau(dim=2, len_scale=10.0, anis=0.5)
    result = iso(model, ([3.0, -1.0], [2.0, 4.0]), 2)
    # x stays; y / 0.5: 2/0.5 = 4, 4/0.5 = 8
    np.testing.assert_allclose(result, [[3.0, -1.0], [4.0, 8.0]])


def test_anisotropy_3d():
    model = Gau(dim=3, anis=[0.5, 0.25])
    result = iso(model, ([1.0], [2.0], [3.0]), 3)
    # [1, 2/0.5 = 4, 3/0.25 = 12]
    np.testing.assert_allclose(result, [[1.0], [4.0], [12.0]])


def test_len_scale_list_2d_defines_anisotropy():
    model = Gau(dim=2, len_scale=[10.0, 2.0])
    result = iso(model, ([10.0], [2.0]), 2)
    # e_y = 2/10 = 0.2; y = 2/0.2 = 10
    np.testing.assert_allclose(result, [[10.0], [10.0]])


def test_two_len_scales_3d_use_latter_for_both_transversal():
    model = Gau(dim=3, len_scale=[10.0, 5.0])
    result = iso(model, ([1.0], [2.0], [3.0]), 3)
    # e_y = e_z = 5/10 = 0.5; [1, 2/0.5 = 4, 3/0.5 = 6]
    np.testing.assert_allclose(result, [[1.0], [4.0], [6.0]])


def test_single_anis_value_3d_applies_to_z():
    model = Gau(dim=3, anis=0.5)
    result = iso(model, ([1.0], [2.0], [3.0]), 3)
    # e_y = 1, e_z = 0.5; [1, 2, 3/0.5 = 6]
    np.testing.assert_allclose(result, [[1.0], [2.0], [6.0]])


@pytest.mark.parametrize("angle", [0.3, 1.2, -2.0])
def test_rotation_2d_preserves_isotropic_distances(angle):
    model = Gau(dim=2, angles=angle)
    pos = np.array([[1.0, -3.0, 0.5], [2.0, 1.0, -4.0]])
    result = iso(model, pos, 2)
    # a rotation preserves the distance to the origin
    np.testing.assert_allclose(
        np.linalg.norm(result, axis=0), np.linalg.norm(pos, axis=0)
    )


def test_rotation_2d_quarter_turn_with_anisotropy():
    model = Gau(dim=2, anis=0.25, angles=np.pi / 2)
    result = iso(model, ([0.0, 1.0], [1.0, 0.0]), 2)
    # main axis now lies along y: (0,1) -> length 1
    # (1,0) is transversal -> length 1/0.25 = 4
    np.testing.assert_allclose(np.linalg.norm(result, axis=0), [1.0, 4.0])


@pytest.mark.parametrize(
    "angles, expected",
    [
        # yaw: x->y, y->x, z->z; unit x, y, z give 1/0.5=2, 1, 1/0.25=4
        ([np.pi / 2, 0.0, 0.0], [2.0, 1.0, 4.0]),
        # pitch: x->z, y->y, z->x; unit x, y, z give 1/0.25=4, 1/0.5=2, 1
        ([0.0, np.pi / 2, 0.0], [4.0, 2.0, 1.0]),
        # roll: x->x, y->z, z->y; unit x, y, z give 1, 1/0.25=4, 1/0.5=2
        ([0.0, 0.0, np.pi / 2], [1.0, 4.0, 2.0]),
    ],
)
def test_rotation_3d_quarter_turns_with_anisotropy(angles, expected):
    model = Gau(dim=3, anis=[0.5, 0.25], angles=angles)
    result = iso(model, np.eye(3), 3)
    np.testing.assert_allclose(np.linalg.norm(result, axis=0), expected)


def test_norm_of_result_matches_spatial_variogram():
    model = Gau(dim=3, var=2.0, len_scale=3.0, anis=[0.5, 0.25], angles=[0.3, 0.5, 0.7])
    pos = np.array([[1.0, -0.5], [0.2, 1.0], [0.4, -0.3]])
    radius = np.linalg.norm(iso(model, pos, 3), axis=0)
    # isotropic variogram of the isometrized distance = spatial variogram
    np.testing.assert_allclose(model.vario_axis(radius), model.vario_spatial(pos))


def test_anisometrize_reverses_isometrize():
    model = Gau(dim=3, anis=[0.5, 0.25], angles=[0.3, 0.5, 0.7])
    pos = np.array([[1.0, -0.5], [0.2, 1.0], [0.4, -0.3]])
    back = model.anisometrize(model.isometrize(pos))
    np.testing.assert_allclose(np.asarray(back).reshape(3, -1), pos)


def test_temporal_time_axis_is_scaled_by_its_anisotropy():
    model = Gau(spatial_dim=2, temporal=True, anis=[0.5, 0.25])
    result = iso(model, ([1.0], [2.0], [3.0]), 3)
    # [x, 2/0.5 = 4, t = 3/0.25 = 12]
    np.testing.assert_allclose(result, [[1.0], [4.0], [12.0]])


def test_latlon_returns_3d_points():
    model = Gau(latlon=True)
    result = np.asarray(model.isometrize(([0.0, 0.3, -0.5], [0.1, 0.2, 0.4])))
    # latlon positions are represented as points in 3D
    assert result.shape == (3, 3)


def test_latlon_equator_and_meridian_arcs_are_equal():
    model = Gau(latlon=True)
    result = iso(model, ([0.0, 0.5, 0.0], [0.0, 0.0, 0.5]), 3)
    # both are a great-circle arc of 0.5 from (0, 0)
    assert dist(result, 0, 1) > 0
    np.testing.assert_allclose(dist(result, 0, 1), dist(result, 0, 2))


def test_latlon_distance_invariant_under_longitude_shift():
    model = Gau(latlon=True)
    result = iso(model, ([0.2, 0.7, 0.2, 0.7], [0.1, 0.4, 1.1, 1.4]), 3)
    # second pair is the first pair shifted by 1.0 in longitude
    np.testing.assert_allclose(dist(result, 0, 1), dist(result, 2, 3))


def test_latlon_distance_is_chordal():
    model = Gau(latlon=True)
    result = iso(model, ([0.0, 0.0, 0.0], [0.0, 1.0, 2.0]), 3)
    # chord of twice the arc is shorter than twice the chord of the arc
    assert dist(result, 0, 2) < 2 * dist(result, 0, 1)


def test_latlon_distances_scale_with_geo_scale():
    pos = ([0.0, 0.5, -0.3], [0.0, 1.0, 2.0])
    unit = iso(Gau(latlon=True), pos, 3)
    scaled = iso(Gau(latlon=True, geo_scale=6371.0), pos, 3)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        # distance in units of geo_scale: 6371 * unit-sphere chord
        np.testing.assert_allclose(dist(scaled, i, j), 6371.0 * dist(unit, i, j))


def test_latlon_temporal_appends_time():
    model = Gau(latlon=True, temporal=True)
    result = iso(model, ([0.2, 0.2], [0.3, 0.3], [1.0, 4.0]), 4)
    # same place, default anis 1: separation is only in time, 4 - 1 = 3
    np.testing.assert_allclose(dist(result, 0, 1), 3.0)


# LOOKS WRONG: latlon replaces r by 2*sin(alpha/2), I would expect geo_scale*2*sin(alpha/2), because len_scale is said to be in geo_scale units (e.g. km).
# LOOKS WRONG: latlon sets `dim` to 3, I would expect 4 when temporal=True, because temporal is said to increase `dim` by 1.
# LOOKS WRONG: `anis_bounds` is described as "Bounds for the nugget", I would expect bounds for the anisotropy ratios, because of its name and the separate `nugget_bounds`.
# NOT SETTLED: The unit of input latitude and longitude is not stated; should isometrize read them as degrees or radians?
# NOT SETTLED: The positive sense of the rotation angles is not stated; does a positive angle turn the main axes counterclockwise or clockwise, particularly for pitch?
