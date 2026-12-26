import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Exponential model: cor(h) = exp(-h), with h = r / len_rescaled."""

    def cor(self, h):
        return np.exp(-h)


class Gau(CovModel):
    """Gaussian-shaped model: cor(h) = exp(-h**2)."""

    def cor(self, h):
        return np.exp(-(h**2))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_1d_isotropic_values_and_symmetry():
    model = Exp(dim=1, var=2.0, len_scale=4.0)
    x = np.array([-8.0, -2.0, 2.0, 8.0])
    # 2*exp(-8/4), 2*exp(-2/4), 2*exp(-2/4), 2*exp(-8/4)
    expected = 2.0 * np.exp([-2.0, -0.5, -0.5, -2.0])
    check(model.cov_spatial((x,)), expected)


def test_2d_isotropic_uses_euclidean_distance():
    model = Exp(dim=2, var=3.0, len_scale=5.0)
    pos = (np.array([3.0, -6.0]), np.array([4.0, 8.0]))
    # distances: sqrt(9+16)=5, sqrt(36+64)=10
    # 3*exp(-5/5), 3*exp(-10/5)
    check(model.cov_spatial(pos), 3.0 * np.exp([-1.0, -2.0]))


def test_model_correlation_function_is_used():
    model = Gau(dim=2, var=1.5, len_scale=2.0)
    pos = (np.array([2.0, 0.0]), np.array([0.0, 4.0]))
    # 1.5*exp(-(2/2)**2), 1.5*exp(-(4/2)**2)
    check(model.cov_spatial(pos), 1.5 * np.exp([-1.0, -4.0]))


def test_origin_gives_variance():
    model = Exp(dim=3, var=2.5, len_scale=3.0, anis=[0.5, 0.2])
    pos = (np.array([0.0]), np.array([0.0]), np.array([0.0]))
    # 2.5*exp(0) = 2.5
    check(model.cov_spatial(pos), [2.5])


def test_nugget_does_not_change_covariance_at_nonzero_distance():
    model = Exp(dim=2, var=2.0, len_scale=2.0, nugget=0.7)
    pos = (np.array([2.0]), np.array([0.0]))
    # 2*exp(-2/2), nugget only acts at r=0
    check(model.cov_spatial(pos), [2.0 * np.exp(-1.0)])


def test_rescale_divides_length_scale():
    model = Exp(dim=2, var=1.0, len_scale=6.0, rescale=2.0)
    pos = (np.array([3.0]), np.array([0.0]))
    # rescaled length = 6/2 = 3, exp(-3/3)
    check(model.cov_spatial(pos), [np.exp(-1.0)])


def test_2d_anisotropy():
    model = Exp(dim=2, var=2.0, len_scale=10.0, anis=0.5)
    pos = (np.array([5.0, 0.0, 6.0]), np.array([0.0, 5.0, 4.0]))
    # l_x=10, l_y=10*0.5=5
    # h: 5/10=0.5, 5/5=1, sqrt((6/10)**2 + (4/5)**2)=1
    check(model.cov_spatial(pos), 2.0 * np.exp([-0.5, -1.0, -1.0]))


def test_3d_anisotropy_from_len_scale_list():
    model = Exp(dim=3, var=1.0, len_scale=[10.0, 5.0, 2.0])
    pos = (
        np.array([10.0, 0.0, 0.0, 10.0]),
        np.array([0.0, 10.0, 0.0, 5.0]),
        np.array([0.0, 0.0, 10.0, 2.0]),
    )
    # h: 10/10=1, 10/5=2, 10/2=5, sqrt(1+1+1)=sqrt(3)
    check(model.cov_spatial(pos), np.exp([-1.0, -2.0, -5.0, -np.sqrt(3.0)]))


def test_3d_two_len_scales_share_transversal_value():
    model = Exp(dim=3, len_scale=[8.0, 4.0])
    pos = (
        np.array([8.0, 0.0, 0.0]),
        np.array([0.0, 8.0, 0.0]),
        np.array([0.0, 0.0, 8.0]),
    )
    # l = (8, 4, 4): h = 1, 2, 2
    check(model.cov_spatial(pos), np.exp([-1.0, -2.0, -2.0]))


def test_3d_single_anis_value_applies_to_z():
    model = Exp(dim=3, len_scale=8.0, anis=0.25)
    pos = (
        np.array([8.0, 0.0, 0.0]),
        np.array([0.0, 8.0, 0.0]),
        np.array([0.0, 0.0, 8.0]),
    )
    # e_y=1, e_z=0.25: l = (8, 8, 2), h = 1, 1, 4
    check(model.cov_spatial(pos), np.exp([-1.0, -1.0, -4.0]))


def test_2d_quarter_turn_swaps_axes():
    model = Exp(dim=2, len_scale=10.0, anis=0.2, angles=np.pi / 2)
    pos = (np.array([10.0, 0.0]), np.array([0.0, 10.0]))
    # main axis (l=10) now along y, transversal (l=10*0.2=2) along x
    # h: 10/2=5, 10/10=1
    check(model.cov_spatial(pos), np.exp([-5.0, -1.0]))


def test_2d_general_angle_main_axis():
    angle = 0.3
    model = Exp(dim=2, len_scale=10.0, anis=0.2, angles=angle)
    d = 10.0
    # both rotation directions are tried; the one along the main axis
    # has h = 10/10 = 1 and the other has a larger h
    pos = (
        d * np.array([np.cos(angle), np.cos(angle)]),
        d * np.array([np.sin(angle), -np.sin(angle)]),
    )
    check(np.max(model.cov_spatial(pos)), np.exp(-1.0))


@pytest.mark.parametrize(
    "angles, lengths_along_xyz",
    [
        # unrotated scales are (12, 6, 3)
        # yaw by 90 deg swaps x and y
        ([np.pi / 2, 0.0, 0.0], (6.0, 12.0, 3.0)),
        # pitch by 90 deg swaps x and z
        ([0.0, np.pi / 2, 0.0], (3.0, 6.0, 12.0)),
        # roll by 90 deg swaps y and z
        ([0.0, 0.0, np.pi / 2], (12.0, 3.0, 6.0)),
    ],
)
def test_3d_quarter_turns(angles, lengths_along_xyz):
    model = Exp(dim=3, len_scale=[12.0, 6.0, 3.0], angles=angles)
    pos = tuple(12.0 * np.eye(3))
    # h = 12 / length along each coordinate axis
    expected = np.exp(-12.0 / np.array(lengths_along_xyz))
    check(model.cov_spatial(pos), expected)


def test_rotation_has_no_effect_on_isotropic_model():
    model = Exp(dim=3, len_scale=2.0, angles=[0.4, 0.7, 1.1])
    pos = (np.array([1.0]), np.array([2.0]), np.array([2.0]))
    # r = sqrt(1+4+4) = 3, exp(-3/2)
    check(model.cov_spatial(pos), [np.exp(-1.5)])


def test_covariance_is_point_symmetric_with_rotation_and_anisotropy():
    model = Exp(dim=3, len_scale=[5.0, 3.0, 2.0], angles=[0.4, 0.7, 1.1])
    pos = np.array([[1.0, -2.0], [2.0, 0.5], [-0.5, 3.0]])
    check(model.cov_spatial(tuple(-pos)), model.cov_spatial(tuple(pos)))


def test_temporal_model_uses_time_as_last_coordinate():
    model = Exp(temporal=True, spatial_dim=2, len_scale=8.0, anis=[0.5, 0.25])
    pos = (
        np.array([8.0, 0.0, 0.0]),
        np.array([0.0, 8.0, 0.0]),
        np.array([0.0, 0.0, 8.0]),
    )
    # l = (8, 4, 2) for (x, y, t): h = 1, 2, 4
    check(model.cov_spatial(pos), np.exp([-1.0, -2.0, -4.0]))


# LOOKS WRONG: `dim` "includes the temporal dimension if temporal is true", yet `temporal=True` "will increase `dim` and `field_dim` by 1"; I would expect only one of these, since together they leave open whether dim=3, temporal=True gives 3 or 4.
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget"; I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
# NOT SETTLED: the positive direction of the rotation angles (including pitch) is not stated; does a positive angle turn the main axes counter-clockwise by the right-hand rule, or the opposite way?
# NOT SETTLED: for latlon=True the meaning of `pos` in cov_spatial is not stated; is it (lat, lon) or Cartesian, and from which reference point is the separation measured?
