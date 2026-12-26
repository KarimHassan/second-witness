import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exponential(CovModel):
    """Minimal concrete model with correlation exp(-h)."""

    def cor(self, h):
        return np.exp(-np.abs(h))


VAR = 2.0
NUGGET = 0.5


def make(**kwargs):
    kwargs.setdefault("var", VAR)
    kwargs.setdefault("nugget", NUGGET)
    kwargs.setdefault("rescale", 1.0)
    return Exponential(**kwargs)


def gamma(h):
    # variogram = var * (1 - cor(h)) + nugget, h = anisotropic distance / len
    return VAR * (1.0 - np.exp(-np.asarray(h, dtype=float))) + NUGGET


def check(model, pos, h):
    result = model.vario_spatial(pos)
    np.testing.assert_allclose(result, gamma(h), rtol=1e-10, atol=1e-12)


def test_1d_distance_is_absolute_value():
    model = make(dim=1, len_scale=2.0)
    # |-1|/2 = 0.5, |4|/2 = 2
    check(model, ([-1.0, 4.0],), [0.5, 2.0])


def test_2d_isotropic_euclidean_distance():
    model = make(dim=2, len_scale=5.0)
    # sqrt(3^2+4^2)/5 = 1, sqrt(6^2+8^2)/5 = 2
    check(model, ([3.0, -6.0], [4.0, 8.0]), [1.0, 2.0])


def test_3d_isotropic_euclidean_distance():
    model = make(dim=3, len_scale=3.0)
    # sqrt(1+4+4)/3 = 1, sqrt(4+16+16)/3 = 2
    check(model, ([1.0, -2.0], [2.0, 4.0], [2.0, -4.0]), [1.0, 2.0])


def test_2d_anisotropy_ratio():
    model = make(dim=2, len_scale=4.0, anis=0.5)
    # len_x = 4, len_y = 0.5*4 = 2
    # (4,0): 4/4 = 1; (0,4): 4/2 = 2; (4,2): sqrt(1^2+1^2) = sqrt(2)
    check(model, ([4.0, 0.0, 4.0], [0.0, 4.0, 2.0]), [1.0, 2.0, np.sqrt(2)])


def test_3d_len_scale_list():
    model = make(dim=3, len_scale=[6.0, 3.0, 2.0])
    # 6/6 = 1, 6/3 = 2, 6/2 = 3
    pos = ([6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0])
    check(model, pos, [1.0, 2.0, 3.0])


def test_3d_two_len_scales_use_latter_for_both_transversal():
    model = make(dim=3, len_scale=[4.0, 2.0])
    # 4/4 = 1, 4/2 = 2, 4/2 = 2
    pos = ([4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0])
    check(model, pos, [1.0, 2.0, 2.0])


def test_3d_single_anis_applies_to_z():
    model = make(dim=3, len_scale=4.0, anis=0.5)
    # e_y = 1, e_z = 0.5: 4/4 = 1, 4/4 = 1, 4/2 = 2
    pos = ([4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0])
    check(model, pos, [1.0, 1.0, 2.0])


def test_2d_rotation_by_quarter_turn():
    model = make(dim=2, len_scale=[4.0, 2.0], angles=np.pi / 2)
    # main axis now along y: (4,0): 4/2 = 2; (0,4): 4/4 = 1
    check(model, ([4.0, 0.0], [0.0, 4.0]), [2.0, 1.0])


def test_2d_rotation_by_half_turn_changes_nothing():
    model = make(dim=2, len_scale=[4.0, 2.0], angles=np.pi)
    # 4/4 = 1, 4/2 = 2, sqrt((4/4)^2 + (2/2)^2) = sqrt(2)
    check(model, ([4.0, 0.0, 4.0], [0.0, 4.0, 2.0]), [1.0, 2.0, np.sqrt(2)])


@pytest.mark.parametrize(
    "angles, h",
    [
        # yaw: x and y swap, so x has len 3, y has len 6, z has len 2
        ([np.pi / 2, 0.0, 0.0], [2.0, 1.0, 3.0]),
        # pitch: x and z swap, so x has len 2, y has len 3, z has len 6
        ([0.0, np.pi / 2, 0.0], [3.0, 2.0, 1.0]),
        # roll: y and z swap, so x has len 6, y has len 2, z has len 3
        ([0.0, 0.0, np.pi / 2], [1.0, 3.0, 2.0]),
    ],
)
def test_3d_single_quarter_turns(angles, h):
    model = make(dim=3, len_scale=[6.0, 3.0, 2.0], angles=angles)
    # each h is 6 divided by the length scale along that coordinate axis
    pos = ([6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0])
    check(model, pos, h)


def test_rotation_has_no_effect_for_isotropic_model():
    model = make(dim=3, len_scale=3.0, angles=[0.3, 0.7, 1.1])
    # sqrt(1+4+4)/3 = 1
    check(model, ([1.0], [2.0], [2.0]), [1.0])


def test_temporal_metric_model():
    model = make(temporal=True, spatial_dim=2, len_scale=[2.0, 2.0, 4.0])
    # (x, y, t): 2/2 = 1; 4/4 = 1; sqrt((2/2)^2 + (4/4)^2) = sqrt(2)
    pos = ([2.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 4.0, 4.0])
    check(model, pos, [1.0, 1.0, np.sqrt(2)])


def test_point_symmetry():
    model = make(dim=3, len_scale=[5.0, 2.0, 1.0], angles=[0.4, 0.2, 0.9])
    pos = np.array([[1.0, -2.0], [0.5, 3.0], [2.0, 1.0]])
    np.testing.assert_allclose(
        model.vario_spatial(pos), model.vario_spatial(-pos), rtol=1e-10
    )


def test_complements_cov_spatial_to_sill():
    model = make(dim=2, len_scale=[5.0, 2.0], angles=0.6)
    pos = ([1.0, -2.0, 7.0], [0.5, 3.0, 1.0])
    # variogram + covariance = var + nugget = 2 + 0.5 = 2.5 (away from r = 0)
    total = model.vario_spatial(pos) + model.cov_spatial(pos)
    np.testing.assert_allclose(total, 2.5, rtol=1e-10)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", but I would expect "Bounds for the anisotropy ratios", since the property is named for `anis` and `nugget_bounds` already covers the nugget.

# NOT SETTLED: the rotation sense and composition of `angles` are not fully stated; which direction is positive for each angle, and are yaw, pitch and roll applied about the rotated or the fixed axes?
# NOT SETTLED: with latlon=True the meaning of `pos` in `vario_spatial` is not stated; is it (lat, lon) in degrees or Cartesian coordinates, and from which reference point is distance measured?
