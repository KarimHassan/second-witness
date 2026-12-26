import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Gauss(CovModel):
    """Minimal concrete model."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float) ** 2)


def test_default_angles_3d_are_three_zeros():
    model = Gauss()
    # default dim=3 -> yaw, pitch, roll; default angle 0.0 -> [0, 0, 0]
    assert isinstance(model.angles, np.ndarray)
    assert model.angles.shape == (3,)
    np.testing.assert_allclose(model.angles, [0.0, 0.0, 0.0])


def test_default_angle_2d_is_one_zero():
    model = Gauss(dim=2)
    # 2D -> only the rotation around the z-axis; default 0.0 -> [0]
    assert isinstance(model.angles, np.ndarray)
    assert model.angles.shape == (1,)
    np.testing.assert_allclose(model.angles, [0.0])


def test_scalar_angle_2d():
    model = Gauss(dim=2, anis=0.5, angles=0.7)
    # one z-rotation of 0.7 rad -> [0.7]
    assert model.angles.shape == (1,)
    np.testing.assert_allclose(model.angles, [0.7])


def test_single_element_list_2d():
    model = Gauss(dim=2, anis=0.5, angles=[1.2])
    # one z-rotation of 1.2 rad -> [1.2]
    assert model.angles.shape == (1,)
    np.testing.assert_allclose(model.angles, [1.2])


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_three_angles_3d_keep_order(container):
    given = container([0.1, 0.2, 0.3])
    model = Gauss(dim=3, anis=[0.5, 0.25], angles=given)
    # yaw=0.1, pitch=0.2, roll=0.3 -> [0.1, 0.2, 0.3]
    assert isinstance(model.angles, np.ndarray)
    assert model.angles.shape == (3,)
    np.testing.assert_allclose(model.angles, [0.1, 0.2, 0.3])


def test_angles_are_in_radians():
    model = Gauss(dim=3, anis=[0.5, 0.25], angles=[np.pi / 2, np.pi / 4, np.pi / 6])
    # documented unit is rad, so no conversion:
    # pi/2 = 1.5707963, pi/4 = 0.7853982, pi/6 = 0.5235988
    np.testing.assert_allclose(
        model.angles, [1.5707963267948966, 0.7853981633974483, 0.5235987755982988]
    )


def test_spatial_dim_two_gives_one_angle():
    model = Gauss(spatial_dim=2, anis=0.5, angles=0.4)
    # spatial_dim=2 without time -> dim=2 -> [0.4]
    assert model.angles.shape == (1,)
    np.testing.assert_allclose(model.angles, [0.4])


def test_default_angles_spatio_temporal_dim_three():
    model = Gauss(temporal=True, spatial_dim=2)
    # dim = 2 spatial + 1 time = 3 -> three angles, all default 0
    assert model.angles.shape == (3,)
    np.testing.assert_allclose(model.angles, [0.0, 0.0, 0.0])


def test_angles_independent_of_len_scale_list():
    model = Gauss(dim=3, len_scale=[10.0, 5.0, 2.0], angles=[0.3, 0.2, 0.1])
    # length scales only set the anisotropy; angles stay [0.3, 0.2, 0.1]
    np.testing.assert_allclose(model.angles, [0.3, 0.2, 0.1])


# NOT SETTLED: a scalar or partial angles input in 3D (or more dimensions), e.g. angles=0.5, has no stated expansion; should it fill only yaw with the rest zero, or apply to every angle?
# NOT SETTLED: latlon=True is said to disable anisotropy and temporal=True adds an axis, but neither says what happens to given rotation angles; should they be kept, or zeroed (all of them, or only those involving time)?
