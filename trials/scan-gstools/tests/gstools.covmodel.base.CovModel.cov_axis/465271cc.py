import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Exponential model: cor(h) = exp(-h), with h = r / len_scale."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class Gau(CovModel):
    """Gaussian-shaped model: cor(h) = exp(-h^2)."""

    def cor(self, h):
        return np.exp(-np.asarray(h) ** 2)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_main_axis_values():
    model = Exp(dim=3, var=2.0, len_scale=4.0)
    r = np.array([0.0, 2.0, 4.0, 8.0])
    # var * exp(-r / 4): 2*exp(0), 2*exp(-0.5), 2*exp(-1), 2*exp(-2)
    expected = [2.0, 2 * np.exp(-0.5), 2 * np.exp(-1.0), 2 * np.exp(-2.0)]
    check(model.cov_axis(r, axis=0), expected)


def test_default_axis_is_main_axis():
    model = Exp(dim=3, var=3.0, len_scale=10.0, anis=[0.5, 0.25])
    # axis 0, length 10: 3*exp(-5/10) = 3*exp(-0.5)
    check(model.cov_axis(5.0), 3 * np.exp(-0.5))


@pytest.mark.parametrize(
    "axis, length",
    [
        (0, 10.0),  # main length scale
        (1, 5.0),  # 10 * 0.5
        (2, 2.5),  # 10 * 0.25
    ],
)
def test_anisotropic_axes(axis, length):
    model = Exp(dim=3, var=1.5, len_scale=10.0, anis=[0.5, 0.25])
    r = np.array([1.0, 5.0, 20.0])
    # 1.5 * exp(-r / length)
    check(model.cov_axis(r, axis=axis), 1.5 * np.exp(-r / length))


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 2.0)])
def test_len_scale_list(axis, length):
    model = Exp(dim=3, var=2.0, len_scale=[10.0, 5.0, 2.0])
    # 2 * exp(-4 / length)
    check(model.cov_axis(4.0, axis=axis), 2 * np.exp(-4.0 / length))


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 5.0), (2, 5.0)])
def test_two_len_scales_in_3d(axis, length):
    model = Exp(dim=3, len_scale=[10.0, 5.0])
    # the second value applies to both transversal axes: exp(-3 / length)
    check(model.cov_axis(3.0, axis=axis), np.exp(-3.0 / length))


@pytest.mark.parametrize("axis, length", [(0, 10.0), (1, 10.0), (2, 3.0)])
def test_single_anis_in_3d(axis, length):
    model = Exp(dim=3, len_scale=10.0, anis=0.3)
    # e_y = 1 and e_z = 0.3, so the lengths are 10, 10, 10*0.3 = 3
    check(model.cov_axis(6.0, axis=axis), np.exp(-6.0 / length))


def test_stretched_transversal_axis():
    model = Exp(dim=2, var=4.0, len_scale=2.0, anis=3.0)
    # length on axis 1 is 2*3 = 6, so 4*exp(-12/6) = 4*exp(-2)
    check(model.cov_axis(12.0, axis=1), 4 * np.exp(-2.0))


def test_gaussian_shape_on_transversal_axis():
    model = Gau(dim=2, var=2.0, len_scale=8.0, anis=0.25)
    # length = 8*0.25 = 2, h = 4/2 = 2, so 2*exp(-4)
    check(model.cov_axis(4.0, axis=1), 2 * np.exp(-4.0))


def test_rescale_divides_length_scale():
    model = Exp(dim=2, var=1.0, len_scale=10.0, anis=0.5, rescale=2.0)
    # axis 0: h = 5 / (10/2) = 1
    check(model.cov_axis(5.0, axis=0), np.exp(-1.0))
    # axis 1: h = 5 / (10*0.5/2) = 2
    check(model.cov_axis(5.0, axis=1), np.exp(-2.0))


def test_nugget_is_not_part_of_covariance():
    model = Exp(dim=3, var=2.0, len_scale=4.0, nugget=0.7, anis=[0.5, 0.25])
    for axis in range(3):
        # the covariance at zero is var = 2, without the nugget 0.7
        check(model.cov_axis(0.0, axis=axis), 2.0)
    # axis 1: length 4*0.5 = 2, so 2*exp(-2/2) = 2*exp(-1)
    check(model.cov_axis(2.0, axis=1), 2 * np.exp(-1.0))


def test_rotation_does_not_change_values_along_model_axes():
    model = Exp(
        dim=3, var=2.0, len_scale=10.0, anis=[0.5, 0.2], angles=[0.4, 0.7, 1.1]
    )
    # lengths are 10, 10*0.5 = 5, 10*0.2 = 2, so h = 1 at r = length
    for axis, length in enumerate([10.0, 5.0, 2.0]):
        check(model.cov_axis(length, axis=axis), 2 * np.exp(-1.0))


def test_agrees_with_spatial_covariance_for_quarter_turn():
    model = Exp(dim=2, var=2.0, len_scale=10.0, anis=0.5, angles=np.pi / 2)
    r = np.array([1.0, 5.0, 10.0])
    zero = np.zeros_like(r)
    # a quarter turn puts axis 0 along y and axis 1 along x
    # axis 0: 2*exp(-r/10); axis 1: 2*exp(-r/5)
    check(model.cov_axis(r, axis=0), 2 * np.exp(-r / 10.0))
    check(model.cov_spatial((zero, r)), model.cov_axis(r, axis=0))
    check(model.cov_axis(r, axis=1), 2 * np.exp(-r / 5.0))
    check(model.cov_spatial((r, zero)), model.cov_axis(r, axis=1))


def test_temporal_axis():
    model = Exp(temporal=True, spatial_dim=2, len_scale=10.0, anis=[0.5, 0.1])
    # time is the last axis: length 10*0.1 = 1, so exp(-2/1)
    check(model.cov_axis(2.0, axis=2), np.exp(-2.0))
    # second spatial axis: length 10*0.5 = 5, so exp(-2/5)
    check(model.cov_axis(2.0, axis=1), np.exp(-0.4))


def test_input_is_not_modified():
    model = Exp(dim=2, len_scale=10.0, anis=0.5)
    r = np.array([1.0, 2.0, 3.0])
    model.cov_axis(r, axis=1)
    np.testing.assert_array_equal(r, [1.0, 2.0, 3.0])


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because the property is named for anisotropy and `nugget_bounds` already covers the nugget.

# NOT SETTLED: With latlon=True, is `r` in `cov_axis` the chordal distance 2*sin(alpha/2) or the great-circle distance, and in which units with respect to geo_scale?
