import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Expo(CovModel):
    """Minimal concrete model with an exponential correlation."""

    def cor(self, h):
        return np.exp(-np.abs(h))


def check(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_isotropic_unrotated_is_identity():
    model = Expo(dim=3)
    pos = np.array([[1.0, -2.0], [3.0, 0.5], [-4.0, 7.0]])
    # anis = (1, 1) and no rotation, so nothing changes
    check(model.anisometrize(pos), pos)


def test_one_dimension_is_identity():
    model = Expo(dim=1, len_scale=5.0)
    pos = np.array([[-3.0, 0.5, 8.0]])
    # there are no transversal axes in 1D, and len_scale is not an anisotropy
    check(model.anisometrize(pos), pos)


def test_2d_anisotropy_scales_transversal_axis():
    model = Expo(dim=2, anis=0.25)
    pos = (np.array([1.0, -2.0]), np.array([4.0, 8.0]))
    # x stays (1, -2); y * 0.25 = (1, 2)
    check(model.anisometrize(pos), [[1.0, -2.0], [1.0, 2.0]])


def test_3d_anisotropy_scales_both_transversal_axes():
    model = Expo(dim=3, anis=[0.5, 0.2])
    pos = np.array([[3.0], [4.0], [10.0]])
    # (3, 4 * 0.5, 10 * 0.2) = (3, 2, 2)
    check(model.anisometrize(pos), [[3.0], [2.0], [2.0]])


def test_3d_single_anis_value_applies_to_z():
    model = Expo(dim=3, anis=0.5)
    pos = np.array([[3.0], [4.0], [10.0]])
    # documented: e_y = 1, e_z = 0.5, so (3, 4, 5)
    check(model.anisometrize(pos), [[3.0], [4.0], [5.0]])


def test_anisotropy_from_len_scale_list():
    model = Expo(dim=3, len_scale=[10.0, 5.0, 2.0])
    pos = np.array([[1.0], [1.0], [1.0]])
    # e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2; main length is not applied
    check(model.anisometrize(pos), [[1.0], [0.5], [0.2]])


def test_2d_quarter_turn():
    model = Expo(dim=2, angles=np.pi / 2)
    pos = np.array([[1.0, 0.0], [0.0, 1.0]])
    # counter-clockwise about z: (1, 0) -> (0, 1); (0, 1) -> (-1, 0)
    check(model.anisometrize(pos), [[0.0, -1.0], [1.0, 0.0]])


def test_2d_scaling_is_applied_along_rotated_axes():
    model = Expo(dim=2, anis=0.5, angles=np.pi / 6)
    pos = np.array([[2.0, 0.0], [0.0, 2.0]])
    # point 1: 2 * (cos30, sin30) = (sqrt(3), 1)
    # point 2: y scaled to 2 * 0.5 = 1, then 1 * (-sin30, cos30)
    #          = (-0.5, sqrt(3) / 2)
    expected = [[np.sqrt(3.0), -0.5], [1.0, np.sqrt(3.0) / 2]]
    check(model.anisometrize(pos), expected)


def test_3d_yaw_only():
    model = Expo(dim=3, anis=[0.5, 0.25], angles=[np.pi / 2, 0.0, 0.0])
    pos = np.array([[2.0], [6.0], [8.0]])
    # scale: (2, 6 * 0.5, 8 * 0.25) = (2, 3, 2)
    # yaw 90 deg about z: (x, y, z) -> (-y, x, z) = (-3, 2, 2)
    check(model.anisometrize(pos), [[-3.0], [2.0], [2.0]])


def test_3d_pitch_only_rotates_about_y():
    model = Expo(dim=3, angles=[0.0, 0.3, 0.0])
    out = np.asarray(model.anisometrize(np.eye(3)))
    # the y axis is fixed
    check(out[:, 1], [0.0, 1.0, 0.0])
    # x stays in the x-z plane at angle 0.3; the sign of z is not tested
    check(np.abs(out[:, 0]), [np.cos(0.3), 0.0, np.sin(0.3)])


def test_3d_roll_only_rotates_about_x():
    model = Expo(dim=3, angles=[0.0, 0.0, 0.4])
    out = np.asarray(model.anisometrize(np.eye(3)))
    # the x axis is fixed
    check(out[:, 0], [1.0, 0.0, 0.0])
    # y stays in the y-z plane at angle 0.4; the sign of z is not tested
    check(np.abs(out[:, 1]), [0.0, np.cos(0.4), np.sin(0.4)])


def test_3d_general_rotation_keeps_lengths_angles_and_handedness():
    model = Expo(dim=3, anis=[0.5, 0.2], angles=[0.7, -0.4, 1.1])
    matrix = np.asarray(model.anisometrize(np.eye(3)))
    # rotation * diag(1, 0.5, 0.2), so M^T M = diag(1, 0.25, 0.04)
    check(matrix.T @ matrix, np.diag([1.0, 0.25, 0.04]))
    # a proper rotation has det +1, so det = 1 * 0.5 * 0.2 = 0.1
    assert np.linalg.det(matrix) == pytest.approx(0.1)


def test_transformation_is_linear():
    model = Expo(dim=3, anis=[0.5, 0.2], angles=[0.7, -0.4, 1.1])
    pos = np.array([[1.0, -2.0, 0.0], [3.0, 0.5, 0.0], [-4.0, 7.0, 0.0]])
    matrix = np.asarray(model.anisometrize(np.eye(3)))
    # a scaling plus rotation is the matrix applied to each column
    check(model.anisometrize(pos), matrix @ pos)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 2, "anis": 0.3, "angles": 0.8},
        {"dim": 3, "anis": [0.5, 0.2], "angles": [0.7, -0.4, 1.1]},
    ],
)
def test_inverts_isometrize(kwargs):
    model = Expo(**kwargs)
    pos = np.arange(1.0, 1.0 + 4 * model.dim).reshape(model.dim, 4)
    # going to isotropic coordinates and back returns the input
    check(model.anisometrize(model.isometrize(pos)), pos)
    check(model.isometrize(model.anisometrize(pos)), pos)


def test_consistent_with_spatial_variogram():
    model = Expo(
        dim=3, var=2.0, len_scale=3.0, anis=[0.5, 0.2], angles=[0.7, -0.4, 1.1]
    )
    iso = np.array([[1.0, 0.0, 2.0], [2.0, 3.0, 0.0], [2.0, 4.0, 0.0]])
    # radii: sqrt(1+4+4) = 3, sqrt(0+9+16) = 5, sqrt(4) = 2
    # gamma(r) = 2 * (1 - exp(-r / 3))
    expected = 2.0 * (1.0 - np.exp(-np.array([3.0, 5.0, 2.0]) / 3.0))
    check(model.vario_spatial(model.anisometrize(iso)), expected)


def test_temporal_axis_is_scaled_by_last_ratio():
    model = Expo(temporal=True, spatial_dim=2, anis=[0.5, 0.1])
    pos = np.array([[1.0], [2.0], [30.0]])
    # (1, 2 * 0.5, 30 * 0.1) = (1, 1, 3)
    check(model.anisometrize(pos), [[1.0], [1.0], [3.0]])


def test_latlon_inverts_isometrize():
    model = Expo(latlon=True)
    # small values are valid latitudes and longitudes in degrees or radians
    pos = np.array([[0.5, -1.0, 1.2], [1.0, 2.0, -0.7]])
    check(model.anisometrize(model.isometrize(pos)), pos)

# NOT SETTLED: The method's text does not give the order of the yaw, pitch and roll rotations or the sign of pitch and roll; which rotation matrix should `anisometrize` apply for combined 3D angles?
# NOT SETTLED: With `latlon=True` the units of the returned latitude and longitude are not stated; are they degrees or radians, and does `geo_scale` affect them?
