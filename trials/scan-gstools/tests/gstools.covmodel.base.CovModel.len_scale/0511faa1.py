import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Minimal exponential model, needed to instantiate the base class."""

    def cor(self, h):
        return np.exp(-h)


def test_default_len_scale():
    model = Exp()
    # documented default: 1.0
    assert model.len_scale == pytest.approx(1.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_scalar_len_scale_is_main_len_scale(dim):
    model = Exp(dim=dim, len_scale=7.5)
    # the given value is the main length scale: 7.5
    assert model.len_scale == pytest.approx(7.5)
    # the same length scale is used in every direction: [7.5] * dim
    np.testing.assert_allclose(model.len_scale_vec, np.full(dim, 7.5))


def test_integer_input_is_returned_as_float():
    model = Exp(len_scale=3)
    # documented return type is float: 3 -> 3.0
    assert isinstance(model.len_scale, float)
    assert model.len_scale == pytest.approx(3.0)


def test_two_len_scales_in_2d():
    model = Exp(dim=2, len_scale=[8.0, 2.0])
    # main = first value = 8
    assert model.len_scale == pytest.approx(8.0)
    # e_y = 2 / 8 = 0.25
    np.testing.assert_allclose(model.anis, [0.25])
    # directions: [8, 8 * 0.25] = [8, 2]
    np.testing.assert_allclose(model.len_scale_vec, [8.0, 2.0])


def test_two_len_scales_in_3d_repeat_transversal_value():
    model = Exp(dim=3, len_scale=[10.0, 5.0])
    # main = 10
    assert model.len_scale == pytest.approx(10.0)
    # e_y = e_z = 5 / 10 = 0.5
    np.testing.assert_allclose(model.anis, [0.5, 0.5])
    # the latter value is used for both transversal directions
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 5.0])


def test_three_len_scales_in_3d():
    model = Exp(dim=3, len_scale=[10.0, 5.0, 2.0])
    # main = 10
    assert model.len_scale == pytest.approx(10.0)
    # e_y = 5 / 10 = 0.5, e_z = 2 / 10 = 0.2
    np.testing.assert_allclose(model.anis, [0.5, 0.2])
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_multiple_len_scales_override_anis():
    model = Exp(dim=3, len_scale=[4.0, 2.0, 1.0], anis=[0.9, 0.8])
    # main = 4
    assert model.len_scale == pytest.approx(4.0)
    # anis argument ignored: [2 / 4, 1 / 4] = [0.5, 0.25]
    np.testing.assert_allclose(model.anis, [0.5, 0.25])


def test_anis_does_not_change_main_len_scale():
    model = Exp(dim=3, len_scale=6.0, anis=[0.5, 0.25])
    # main stays 6
    assert model.len_scale == pytest.approx(6.0)
    # directions: [6, 6 * 0.5, 6 * 0.25] = [6, 3, 1.5]
    np.testing.assert_allclose(model.len_scale_vec, [6.0, 3.0, 1.5])


def test_rotation_does_not_change_len_scale():
    model = Exp(dim=2, len_scale=[9.0, 3.0], angles=0.7)
    # rotation changes orientation only: main stays 9
    assert model.len_scale == pytest.approx(9.0)


def test_var_and_nugget_do_not_change_len_scale():
    model = Exp(len_scale=2.5, var=4.0, nugget=1.0)
    # independent parameters: 2.5
    assert model.len_scale == pytest.approx(2.5)


def test_rescale_leaves_len_scale_and_divides_rescaled_one():
    model = Exp(len_scale=10.0, rescale=4.0)
    # len_scale is the unrescaled value: 10
    assert model.len_scale == pytest.approx(10.0)
    # rescale divides the length scale: 10 / 4 = 2.5
    assert model.len_rescaled == pytest.approx(2.5)


def test_latlon_len_scale_is_in_geo_scale_units():
    model = Exp(latlon=True, geo_scale=6371.0, len_scale=500.0)
    # geo_scale gives len_scale its unit; the value stays 500
    assert model.len_scale == pytest.approx(500.0)


def test_latlon_disables_anisotropy():
    model = Exp(latlon=True, len_scale=0.4, anis=[0.5, 0.25])
    # main stays 0.4
    assert model.len_scale == pytest.approx(0.4)
    # anisotropy disabled: every direction 0.4
    np.testing.assert_allclose(model.len_scale_vec, [0.4, 0.4, 0.4])


def test_temporal_model_main_len_scale():
    model = Exp(temporal=True, spatial_dim=2, len_scale=[4.0, 2.0, 1.0])
    # main = first value = 4
    assert model.len_scale == pytest.approx(4.0)
    # [4, 4 * (2 / 4), 4 * (1 / 4)] = [4, 2, 1]
    np.testing.assert_allclose(model.len_scale_vec, [4.0, 2.0, 1.0])


def test_integral_scale_overrides_len_scale():
    first = Exp(len_scale=1.0, integral_scale=5.0)
    second = Exp(len_scale=100.0, integral_scale=5.0)
    # len_scale argument is ignored, so both results agree
    assert first.len_scale == pytest.approx(second.len_scale)
    # the recalculated len_scale yields the requested integral scale: 5
    assert first.integral_scale == pytest.approx(5.0, rel=1e-4)
    assert second.integral_scale == pytest.approx(5.0, rel=1e-4)


def test_recalculated_len_scale_reproduces_integral_scale():
    source = Exp(integral_scale=3.0)
    rebuilt = Exp(len_scale=source.len_scale)
    # a model built from the recalculated len_scale has integral scale 3
    assert rebuilt.integral_scale == pytest.approx(3.0, rel=1e-4)

# LOOKS WRONG: `dim` "includes the temporal dimension if temporal is true", but `temporal` says setting it "will increase `dim` and `field_dim` by 1"; I would expect only one of these, since together they leave the meaning of `dim=3, temporal=True` ambiguous (3 or 4).
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget"; I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.
# NOT SETTLED: The integral scale has no stated formula, so the numerical `len_scale` obtained from `integral_scale` is not tested directly: is it defined as the integral of the correlation from 0 to infinity, with `rescale` applied?
