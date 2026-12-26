import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Expo(CovModel):
    """User-defined model with correlation exp(-h)."""

    def cor(self, h):
        return np.exp(-h)


class Gauss(CovModel):
    """User-defined model with correlation exp(-h^2)."""

    def cor(self, h):
        return np.exp(-(h**2))


R = np.array([0.5, 1.0, 4.0, 12.0])


def expected_exp(r, length, var=2.0, nugget=0.3):
    # variogram = var * (1 - cor(r / length)) + nugget, for r > 0
    return var * (1.0 - np.exp(-np.asarray(r) / length)) + nugget


def make_3d(**kwargs):
    args = dict(dim=3, var=2.0, len_scale=10.0, nugget=0.3, anis=[0.5, 0.2])
    args.update(kwargs)
    return Expo(**args)


def test_main_axis_value():
    model = make_3d()
    # 2 * (1 - exp(-4/10)) + 0.3
    expected = 2.0 * (1.0 - np.exp(-0.4)) + 0.3
    assert model.vario_axis(4.0, axis=0) == pytest.approx(expected)


def test_second_axis_value():
    model = make_3d()
    # length along y = 10 * 0.5 = 5; 2 * (1 - exp(-4/5)) + 0.3
    expected = 2.0 * (1.0 - np.exp(-0.8)) + 0.3
    assert model.vario_axis(4.0, axis=1) == pytest.approx(expected)


def test_third_axis_value():
    model = make_3d()
    # length along z = 10 * 0.2 = 2; 2 * (1 - exp(-4/2)) + 0.3
    expected = 2.0 * (1.0 - np.exp(-2.0)) + 0.3
    assert model.vario_axis(4.0, axis=2) == pytest.approx(expected)


def test_default_axis_is_main_axis():
    model = make_3d()
    # axis 0 has length 10
    np.testing.assert_allclose(model.vario_axis(R), expected_exp(R, 10.0))


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 2.0)])
def test_array_input(axis, length):
    # lengths: 10, 10 * 0.5 = 5, 10 * 0.2 = 2
    result = make_3d().vario_axis(R, axis=axis)
    assert np.shape(result) == R.shape
    np.testing.assert_allclose(result, expected_exp(R, length))


@pytest.mark.parametrize("axis, length", [(0, 8.0), (1, 2.0)])
def test_2d_model(axis, length):
    model = Expo(dim=2, var=2.0, len_scale=8.0, nugget=0.3, anis=0.25)
    # lengths: 8, 8 * 0.25 = 2
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 2.0)])
def test_length_scale_list(axis, length):
    model = Expo(dim=3, var=2.0, len_scale=[10.0, 5.0, 2.0], nugget=0.3)
    # the given length scale of each direction applies
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 5.0)])
def test_two_length_scales_in_3d(axis, length):
    model = Expo(dim=3, var=2.0, len_scale=[10.0, 5.0], nugget=0.3)
    # the second value is used for both transversal directions
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 10.0), (2, 5.0)])
def test_single_anisotropy_value_in_3d(axis, length):
    model = make_3d(anis=0.5)
    # e_y = 1 -> 10; e_z = 0.5 -> 10 * 0.5 = 5
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_isotropic_model_same_on_all_axes(axis):
    model = make_3d(anis=1.0)
    # every direction has length 10
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, 10.0)
    )


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 2.0)])
def test_rotation_does_not_change_values_along_own_axes(axis, length):
    model = make_3d(angles=[0.7, -0.4, 1.1])
    # the axes rotate with the model, so lengths stay 10, 5, 2
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_matches_spatial_variogram_without_rotation(axis):
    model = make_3d()
    pos = np.zeros((3, R.size))
    pos[axis] = R
    # lengths: 10, 10 * 0.5 = 5, 10 * 0.2 = 2
    length = [10.0, 5.0, 2.0][axis]
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )
    np.testing.assert_allclose(
        model.vario_spatial(tuple(pos)), model.vario_axis(R, axis=axis)
    )


@pytest.mark.parametrize("axis, length", [(0, 5.0), (1, 2.5)])
def test_rescale_divides_length_scale(axis, length):
    model = Expo(
        dim=2, var=2.0, len_scale=10.0, nugget=0.3, anis=0.5, rescale=2.0
    )
    # lengths: 10 / 2 = 5, 10 * 0.5 / 2 = 2.5
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 2.0)])
def test_temporal_model_time_is_last_axis(axis, length):
    model = Expo(
        temporal=True,
        spatial_dim=2,
        var=2.0,
        len_scale=10.0,
        nugget=0.3,
        anis=[0.5, 0.2],
    )
    # x: 10, y: 10 * 0.5 = 5, t: 10 * 0.2 = 2
    np.testing.assert_allclose(
        model.vario_axis(R, axis=axis), expected_exp(R, length)
    )


def test_other_correlation_function():
    model = Gauss(dim=2, var=3.0, len_scale=4.0, nugget=0.5, anis=0.5)
    # length along y = 4 * 0.5 = 2; 3 * (1 - exp(-(3/2)^2)) + 0.5
    expected = 3.0 * (1.0 - np.exp(-2.25)) + 0.5
    assert model.vario_axis(3.0, axis=1) == pytest.approx(expected)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_large_distance_reaches_sill(axis):
    model = make_3d()
    # sill = var + nugget = 2 + 0.3 = 2.3
    assert model.vario_axis(1e4, axis=axis) == pytest.approx(2.3)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_small_distance_approaches_nugget(axis):
    model = make_3d()
    # exp(-1e-10 / length) is about 1, so the value is about the nugget 0.3
    assert model.vario_axis(1e-10, axis=axis) == pytest.approx(0.3, abs=1e-8)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_variogram_complements_covariance(axis):
    model = make_3d()
    # variogram + covariance = var + nugget = 2 + 0.3 = 2.3 for r > 0
    total = model.vario_axis(R, axis=axis) + model.cov_axis(R, axis=axis)
    np.testing.assert_allclose(total, np.full(R.shape, 2.3))


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
# NOT SETTLED: For latlon=True models, is `r` in `vario_axis` a great-circle distance in geo_scale units or the chordal (Yadrenko) distance 2*sin(alpha/2), and what does `axis` mean when anisotropy is disabled?
