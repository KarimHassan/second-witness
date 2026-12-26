import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Exponential model, used as a minimal concrete CovModel."""

    def cor(self, h):
        return np.exp(-h)


def test_returns_numpy_array_with_one_entry_per_direction():
    vec = Exp(dim=3, len_scale=2.0).len_scale_vec
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (3,)


def test_default_model_is_isotropic_unit_length():
    # len_scale = 1, anis = 1 -> [1, 1*1, 1*1]
    np.testing.assert_allclose(Exp().len_scale_vec, [1.0, 1.0, 1.0])


def test_anisotropy_ratios_scale_transversal_directions():
    model = Exp(dim=3, len_scale=10.0, anis=[0.5, 0.2])
    # [10, 10*0.5, 10*0.2] = [10, 5, 2]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_anisotropy_ratios_larger_than_one():
    model = Exp(dim=3, len_scale=3.0, anis=[2.0, 4.0])
    # [3, 3*2, 3*4] = [3, 6, 12]
    np.testing.assert_allclose(model.len_scale_vec, [3.0, 6.0, 12.0])


def test_three_len_scales_are_returned_per_direction():
    model = Exp(dim=3, len_scale=[10.0, 5.0, 2.0])
    # anis = [5/10, 2/10]; vec = [10, 10*0.5, 10*0.2] = [10, 5, 2]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_two_len_scales_in_3d_repeat_the_latter():
    model = Exp(dim=3, len_scale=[10.0, 4.0])
    # latter value is used for both transversal directions -> [10, 4, 4]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 4.0, 4.0])


def test_len_scale_list_overrides_anis():
    model = Exp(dim=3, len_scale=[8.0, 4.0, 2.0], anis=[3.0, 3.0])
    # anis is ignored if multiple len_scales are given -> [8, 4, 2]
    np.testing.assert_allclose(model.len_scale_vec, [8.0, 4.0, 2.0])


def test_single_anis_value_in_3d_applies_to_z():
    model = Exp(dim=3, len_scale=6.0, anis=0.5)
    # e_y = 1, e_z = 0.5 -> [6, 6*1, 6*0.5] = [6, 6, 3]
    np.testing.assert_allclose(model.len_scale_vec, [6.0, 6.0, 3.0])


def test_two_dimensional_model():
    model = Exp(dim=2, len_scale=4.0, anis=0.25)
    # [4, 4*0.25] = [4, 1]
    assert model.len_scale_vec.shape == (2,)
    np.testing.assert_allclose(model.len_scale_vec, [4.0, 1.0])


def test_one_dimensional_model():
    model = Exp(dim=1, len_scale=7.0)
    # only the main direction -> [7]
    assert model.len_scale_vec.shape == (1,)
    np.testing.assert_allclose(model.len_scale_vec, [7.0])


def test_four_dimensional_model():
    model = Exp(dim=4, len_scale=10.0, anis=[0.5, 0.2, 0.1])
    vec = model.len_scale_vec
    assert vec.shape == (4,)
    # documented entries: [10, 10*0.5, 10*0.2] = [10, 5, 2]
    np.testing.assert_allclose(vec[:3], [10.0, 5.0, 2.0])


@pytest.mark.parametrize("angles", [0.3, [0.3, 0.5, 0.7]])
def test_rotation_does_not_change_length_scales(angles):
    model = Exp(dim=3, len_scale=10.0, anis=[0.5, 0.2], angles=angles)
    # lengths along the model's own axes: [10, 5, 2]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_rescale_does_not_enter_length_scale_vector():
    model = Exp(dim=3, len_scale=10.0, anis=[0.5, 0.2], rescale=4.0)
    # uses len_scale, not len_scale/rescale -> [10, 5, 2]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_variance_and_nugget_do_not_affect_result():
    model = Exp(dim=3, var=5.0, nugget=2.0, len_scale=10.0, anis=[0.5, 0.2])
    # [10, 5, 2]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_integral_scale_determines_length_scale_vector():
    model = Exp(dim=3, integral_scale=7.0, anis=[0.5, 0.2])
    # integral of exp(-r/l) over [0, inf) is l, so l = 7
    # [7, 7*0.5, 7*0.2] = [7, 3.5, 1.4]
    np.testing.assert_allclose(model.len_scale_vec, [7.0, 3.5, 1.4], rtol=1e-4)


def test_temporal_model_includes_time_direction():
    model = Exp(temporal=True, spatial_dim=2, len_scale=10.0, anis=[0.5, 0.2])
    # dim = 2 + 1 = 3 -> [10, 10*0.5, 10*0.2] = [10, 5, 2]
    np.testing.assert_allclose(model.len_scale_vec, [10.0, 5.0, 2.0])


def test_latlon_model_has_no_anisotropy():
    model = Exp(latlon=True, len_scale=0.5, anis=[0.5, 0.2])
    # anisotropy is disabled -> every entry equals len_scale = 0.5
    vec = model.len_scale_vec
    np.testing.assert_allclose(vec, np.full(vec.shape, 0.5))


# NOT SETTLED: With latlon=True the internal dim is 3 while positions are (lat, lon), so should "each direction" give three entries or two?
