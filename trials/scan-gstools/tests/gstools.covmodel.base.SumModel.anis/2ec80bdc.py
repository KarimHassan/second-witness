import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.base import SumModel


def assert_anis(model, expected):
    anis = model.anis
    assert isinstance(anis, np.ndarray)
    assert anis.shape == (len(expected),)
    np.testing.assert_allclose(anis, expected)


def test_empty_sum_default_is_isotropic_3d():
    # default dim = 3, so dim - 1 = 2 ratios, each 1.0
    assert_anis(SumModel(), [1.0, 1.0])


@pytest.mark.parametrize(
    "dim, expected",
    [
        (2, [1.0]),  # 2 - 1 = 1 ratio
        (3, [1.0, 1.0]),  # 3 - 1 = 2 ratios
    ],
)
def test_default_from_model_classes_is_isotropic(dim, expected):
    assert_anis(SumModel(Gaussian, Exponential, dim=dim), expected)


def test_empty_sum_with_explicit_anis():
    # [e_y, e_z] = [0.5, 0.25] as given
    assert_anis(SumModel(dim=3, anis=[0.5, 0.25]), [0.5, 0.25])


def test_explicit_anis_2d():
    # single transversal direction: e_y = 0.3
    model = SumModel(Gaussian, Exponential, dim=2, anis=0.3)
    assert_anis(model, [0.3])


def test_explicit_anis_3d():
    model = SumModel(Gaussian, Exponential, dim=3, anis=[0.5, 0.25])
    assert_anis(model, [0.5, 0.25])


def test_single_anis_value_in_3d_sets_e_y_to_one():
    # documented: e_y = 1, the given value is e_z = 0.4
    model = SumModel(Gaussian, Exponential, dim=3, anis=0.4)
    assert_anis(model, [1.0, 0.4])


def test_anis_taken_from_given_instances():
    m1 = Gaussian(dim=3, anis=[0.5, 0.25])
    m2 = Exponential(dim=3, anis=[0.5, 0.25])
    assert_anis(SumModel(m1, m2), [0.5, 0.25])


def test_anis_from_instances_built_with_directional_len_scales():
    # m1: e_y = 5/10 = 0.5, e_z = 2/10 = 0.2
    m1 = Gaussian(dim=3, len_scale=[10, 5, 2])
    # m2: e_y = 10/20 = 0.5, e_z = 4/20 = 0.2
    m2 = Exponential(dim=3, len_scale=[20, 10, 4])
    assert_anis(SumModel(m1, m2), [0.5, 0.2])


def test_anis_unaffected_by_sub_model_vars_and_len_scales():
    m1 = Gaussian(dim=3, anis=[0.5, 0.25])
    m2 = Exponential(dim=3, anis=[0.5, 0.25])
    model = SumModel(m1, m2, vars=[1.0, 3.0], len_scales=[2.0, 10.0])
    # ratios are relative to each main length scale, so stay [0.5, 0.25]
    assert_anis(model, [0.5, 0.25])


def test_anis_unaffected_by_total_var_and_len_scale_reset():
    model = SumModel(Gaussian, Exponential, dim=3, anis=[0.5, 0.25])
    model.var = 4.0
    model.len_scale = 20.0
    # isotropic rescaling of variances and lengths: ratios stay [0.5, 0.25]
    assert_anis(model, [0.5, 0.25])


def test_anis_unaffected_by_scalar_integral_scale():
    model = SumModel(
        Gaussian, Exponential, dim=3, anis=[0.5, 0.25], integral_scale=7.0
    )
    # one scalar changes only the main length scale: ratios stay [0.5, 0.25]
    assert_anis(model, [0.5, 0.25])


def test_temporal_anis_includes_time_direction():
    model = SumModel(
        Gaussian, Exponential, temporal=True, spatial_dim=2, anis=[0.5, 0.25]
    )
    # dim = 2 spatial + 1 time = 3, so 3 - 1 = 2 ratios
    assert_anis(model, [0.5, 0.25])


def test_latlon_disables_anisotropy():
    model = SumModel(Gaussian, Exponential, latlon=True, anis=[0.5, 0.25])
    # latlon: dim = 3 and no anisotropy, so 2 ratios of 1.0
    assert_anis(model, [1.0, 1.0])


# LOOKS WRONG: "anis will be ignored, if multiple len_scales are given", I would expect this to mean a per-axis list passed as len_scale, since in SumModel len_scales are the sub-model length scales and should not override anis.
# LOOKS WRONG: anis_bounds is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since the property is named for anis.
# LOOKS WRONG: opt_arg text names "length_scale_<i>" and "length_scales", I would expect "len_scale_<i>" and "len_scales", since the parameter and property are called len_scales.
# NOT SETTLED: with latlon=True and temporal=True, is the space-time anisotropy ratio also disabled (set to 1), or only the spatial anisotropy?
