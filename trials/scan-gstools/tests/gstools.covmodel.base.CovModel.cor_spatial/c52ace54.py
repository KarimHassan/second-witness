import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-h)


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(h**2))


def check(model, pos, expected):
    result = np.ravel(model.cor_spatial(pos))
    expected = np.ravel(expected)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)


def test_1d_isotropic():
    model = Exp(dim=1, len_scale=2.0)
    # r = |x| = 0, 2, 4 -> r/2 = 0, 1, 2
    check(model, ([0.0, 2.0, -4.0],), [1.0, np.exp(-1), np.exp(-2)])


def test_2d_isotropic_uses_euclidean_distance():
    model = Exp(dim=2, len_scale=5.0)
    # r = sqrt(3^2 + 4^2) = 5 -> 5/5 = 1; r = 10 -> 2
    check(model, ([3.0, -6.0], [4.0, 8.0]), [np.exp(-1), np.exp(-2)])


def test_3d_isotropic_uses_euclidean_distance():
    model = Exp(dim=3, len_scale=3.0)
    # r = sqrt(1 + 4 + 4) = 3 -> 3/3 = 1
    check(model, ([1.0], [2.0], [2.0]), [np.exp(-1)])


def test_other_correlation_function():
    model = Gau(dim=2, len_scale=2.0)
    # r = 4 -> h = 2 -> exp(-4)
    check(model, ([4.0], [0.0]), [np.exp(-4)])


def test_variance_and_nugget_do_not_change_correlation():
    model = Exp(dim=2, var=7.0, nugget=3.0, len_scale=2.0)
    # correlation is normalized: 1 at origin, exp(-2/2) at r = 2
    check(model, ([0.0, 2.0], [0.0, 0.0]), [1.0, np.exp(-1)])


def test_rescale_divides_length_scale():
    model = Exp(dim=2, len_scale=4.0, rescale=2.0)
    # rescaled length = 4/2 = 2; r = 2 -> exp(-1)
    check(model, ([2.0], [0.0]), [np.exp(-1)])


def test_2d_anisotropy():
    model = Exp(dim=2, len_scale=4.0, anis=0.5)
    # l_x = 4, l_y = 0.5*4 = 2
    # (4,0): 4/4 = 1; (0,4): 4/2 = 2; (4,2): sqrt(1^2 + 1^2) = sqrt(2)
    check(
        model,
        ([4.0, 0.0, 4.0], [0.0, 4.0, 2.0]),
        [np.exp(-1), np.exp(-2), np.exp(-np.sqrt(2))],
    )


def test_len_scale_list_sets_anisotropy():
    model = Exp(dim=3, len_scale=[8.0, 4.0, 2.0])
    # 8/8 = 1; 8/4 = 2; 8/2 = 4
    check(
        model,
        ([8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]),
        [np.exp(-1), np.exp(-2), np.exp(-4)],
    )


def test_two_len_scales_in_3d_apply_latter_to_both_transversal():
    model = Exp(dim=3, len_scale=[4.0, 2.0])
    # l = (4, 2, 2): 4/4 = 1; 4/2 = 2; 4/2 = 2
    check(
        model,
        ([4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]),
        [np.exp(-1), np.exp(-2), np.exp(-2)],
    )


def test_single_anis_in_3d_applies_to_z():
    model = Exp(dim=3, len_scale=4.0, anis=0.5)
    # e_y = 1, e_z = 0.5 -> l = (4, 4, 2)
    check(
        model,
        ([4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]),
        [np.exp(-1), np.exp(-1), np.exp(-2)],
    )


def test_2d_rotation_quarter_turn_swaps_axes():
    model = Exp(dim=2, len_scale=4.0, anis=0.5, angles=np.pi / 2)
    # main axis along y (l=4), transversal along x (l=2)
    # (4,0): 4/2 = 2; (0,4): 4/4 = 1
    check(model, ([4.0, 0.0], [0.0, 4.0]), [np.exp(-2), np.exp(-1)])


def test_2d_rotation_diagonal_independent_of_sense():
    model = Exp(dim=2, len_scale=2.0, anis=0.5, angles=np.pi / 4)
    a = np.sqrt(2.0)
    # both points have length 2; one lies on the main axis: 2/2 = 1,
    # the other on the transversal axis: 2/1 = 2
    result = np.sort(np.ravel(model.cor_spatial(([a, -a], [a, a]))))
    np.testing.assert_allclose(result, [np.exp(-2), np.exp(-1)], rtol=1e-10)


def test_rotation_of_isotropic_model_has_no_effect():
    model = Exp(dim=2, len_scale=5.0, angles=0.7)
    # r = 5 -> 5/5 = 1
    check(model, ([3.0], [4.0]), [np.exp(-1)])


@pytest.mark.parametrize(
    "angles, expected",
    [
        # l = (4, 2, 1) on unrotated axes; unit points along x, y, z
        # yaw swaps x and y: l_x, l_y, l_z = 2, 4, 1
        ([np.pi / 2, 0.0, 0.0], [np.exp(-1 / 2), np.exp(-1 / 4), np.exp(-1)]),
        # pitch swaps x and z: l_x, l_y, l_z = 1, 2, 4
        ([0.0, np.pi / 2, 0.0], [np.exp(-1), np.exp(-1 / 2), np.exp(-1 / 4)]),
        # roll swaps y and z: l_x, l_y, l_z = 4, 1, 2
        ([0.0, 0.0, np.pi / 2], [np.exp(-1 / 4), np.exp(-1), np.exp(-1 / 2)]),
        # yaw then pitch about the new y-axis: main -> z, second -> x,
        # third -> y: l_x, l_y, l_z = 2, 1, 4
        (
            [np.pi / 2, np.pi / 2, 0.0],
            [np.exp(-1 / 2), np.exp(-1), np.exp(-1 / 4)],
        ),
    ],
)
def test_3d_rotation(angles, expected):
    model = Exp(dim=3, len_scale=4.0, anis=[0.5, 0.25], angles=angles)
    check(model, np.eye(3), expected)


def test_temporal_time_is_last_coordinate():
    model = Exp(
        temporal=True,
        spatial_dim=2,
        len_scale=4.0,
        anis=[0.5, 0.25],
        angles=np.pi / 2,
    )
    # spatial rotation: l_x = 2, l_y = 4; l_t = 0.25*4 = 1
    # unit points: exp(-1/2), exp(-1/4), exp(-1/1)
    check(model, np.eye(3), [np.exp(-1 / 2), np.exp(-1 / 4), np.exp(-1)])


def test_point_symmetry():
    model = Exp(dim=3, len_scale=3.0, anis=[0.5, 0.25], angles=[0.3, 0.5, 0.7])
    pos = np.array([[1.0, -2.0], [0.5, 3.0], [-1.5, 0.2]])
    # a stationary correlation satisfies C(h) = C(-h)
    np.testing.assert_allclose(
        model.cor_spatial(pos), model.cor_spatial(-pos), rtol=1e-10
    )


# LOOKS WRONG: `temporal` is said to "increase `dim` and `field_dim` by 1", but `dim` is also said to already include the temporal dimension; I would expect only one of these to apply to a given `dim`, since together they leave the result of `dim=3, temporal=True` unclear.
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", but I would expect "Bounds for the anisotropy ratios", since the property is named for `anis` and `nugget_bounds` already covers the nugget.
# NOT SETTLED: the sense of a positive rotation angle is not stated; does it turn the main axes counterclockwise (right-hand rule) or clockwise?
# NOT SETTLED: for `latlon=True` it is not stated what `cor_spatial` measures distance from; what reference point and input units should `pos` have?
