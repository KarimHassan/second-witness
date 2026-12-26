import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class ExpModel(CovModel):
    """Exponential correlation: exp(-r / len_rescaled)."""

    def correlation(self, r):
        return np.exp(-np.abs(r) / self.len_rescaled)


R = np.array([0.0, 5.0, 10.0, 20.0])


def make_3d(**kwargs):
    # length scales: x = 10, y = 10 * 0.5 = 5, z = 10 * 0.25 = 2.5
    params = dict(dim=3, len_scale=10.0, anis=[0.5, 0.25])
    params.update(kwargs)
    return ExpModel(**params)


def test_main_axis_uses_main_length_scale():
    # r / 10 = 0, 0.5, 1, 2
    expected = np.exp([0.0, -0.5, -1.0, -2.0])
    np.testing.assert_allclose(make_3d().cor_axis(R, axis=0), expected)


def test_default_axis_is_main_axis():
    # r / 10 = 0, 0.5, 1, 2
    expected = np.exp([0.0, -0.5, -1.0, -2.0])
    np.testing.assert_allclose(make_3d().cor_axis(R), expected)


def test_second_axis_uses_y_length_scale():
    # r / (10 * 0.5) = r / 5 = 0, 1, 2, 4
    expected = np.exp([0.0, -1.0, -2.0, -4.0])
    np.testing.assert_allclose(make_3d().cor_axis(R, axis=1), expected)


def test_third_axis_uses_z_length_scale():
    # r / (10 * 0.25) = r / 2.5 = 0, 2, 4, 8
    expected = np.exp([0.0, -2.0, -4.0, -8.0])
    np.testing.assert_allclose(make_3d().cor_axis(R, axis=2), expected)


def test_anisotropy_ratio_larger_than_one():
    model = ExpModel(dim=2, len_scale=10.0, anis=2.0)
    # r / (10 * 2) = 20 / 20 = 1
    np.testing.assert_allclose(model.cor_axis(20.0, axis=1), np.exp(-1.0))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_isotropic_model_is_equal_on_all_axes(axis):
    model = ExpModel(dim=3, len_scale=10.0)
    # r / 10 = 0, 0.5, 1, 2
    expected = np.exp([0.0, -0.5, -1.0, -2.0])
    np.testing.assert_allclose(model.cor_axis(R, axis=axis), expected)


@pytest.mark.parametrize(
    "axis, exponent",
    [
        (0, -1.0),  # -10 / 10
        (1, -2.0),  # -10 / 5
        (2, -5.0),  # -10 / 2
    ],
)
def test_length_scale_list(axis, exponent):
    model = ExpModel(dim=3, len_scale=[10.0, 5.0, 2.0])
    np.testing.assert_allclose(
        model.cor_axis(10.0, axis=axis), np.exp(exponent)
    )


@pytest.mark.parametrize(
    "axis, exponent",
    [
        (0, -1.0),  # -10 / 10
        (1, -2.0),  # -10 / 5
        (2, -2.0),  # -10 / 5, second value used for both transversal axes
    ],
)
def test_two_length_scales_in_3d(axis, exponent):
    model = ExpModel(dim=3, len_scale=[10.0, 5.0])
    np.testing.assert_allclose(
        model.cor_axis(10.0, axis=axis), np.exp(exponent)
    )


@pytest.mark.parametrize(
    "axis, exponent",
    [
        (0, -1.0),  # -10 / 10
        (1, -1.0),  # -10 / (10 * 1), e_y is set to 1
        (2, -2.0),  # -10 / (10 * 0.5)
    ],
)
def test_single_anisotropy_value_in_3d(axis, exponent):
    model = ExpModel(dim=3, len_scale=10.0, anis=0.5)
    np.testing.assert_allclose(
        model.cor_axis(10.0, axis=axis), np.exp(exponent)
    )


@pytest.mark.parametrize(
    "axis, exponent",
    [
        (0, -1.0),  # -10 / 10
        (1, -2.0),  # -10 / (10 * 0.5)
        (2, -4.0),  # -10 / (10 * 0.25)
    ],
)
def test_rotation_does_not_change_values_along_model_axes(axis, exponent):
    model = make_3d(angles=[0.3, 0.7, 1.1])
    np.testing.assert_allclose(
        model.cor_axis(10.0, axis=axis), np.exp(exponent)
    )


def test_variance_and_nugget_do_not_scale_correlation():
    model = make_3d(var=4.0, nugget=1.5)
    # r / 5 = 0, 1, 2, 4; neither var = 4 nor nugget = 1.5 enters
    expected = np.exp([0.0, -1.0, -2.0, -4.0])
    np.testing.assert_allclose(model.cor_axis(R, axis=1), expected)


def test_rescale_divides_length_scale():
    model = make_3d(rescale=2.0)
    # y scale: (10 / 2) * 0.5 = 2.5; 5 / 2.5 = 2
    np.testing.assert_allclose(model.cor_axis(5.0, axis=1), np.exp(-2.0))


def test_temporal_axis_is_last_axis():
    model = ExpModel(
        temporal=True, spatial_dim=2, len_scale=10.0, anis=[0.5, 0.2]
    )
    # time scale: 10 * 0.2 = 2; 4 / 2 = 2
    np.testing.assert_allclose(model.cor_axis(4.0, axis=2), np.exp(-2.0))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_consistent_with_covariance_along_axis(axis):
    model = make_3d(var=4.0, nugget=1.5)
    # correlation = covariance / variance = cov_axis / 4
    np.testing.assert_allclose(
        model.cor_axis(R, axis=axis), model.cov_axis(R, axis=axis) / 4.0
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_consistent_with_spatial_correlation_without_rotation(axis):
    model = make_3d()
    pos = np.zeros((3, R.size))
    pos[axis] = R
    np.testing.assert_allclose(
        model.cor_axis(R, axis=axis), model.cor_spatial(pos)
    )


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.
