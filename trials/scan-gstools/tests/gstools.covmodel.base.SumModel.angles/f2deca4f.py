import numpy as np
import pytest

from gstools import Exponential, Gaussian
from gstools.covmodel.base import SumModel


def assert_angles(model, expected):
    assert isinstance(model.angles, np.ndarray)
    assert model.angles.shape == np.shape(expected)
    np.testing.assert_allclose(model.angles, expected, rtol=0, atol=1e-12)


def test_default_angles_with_subclasses_are_zero_in_3d():
    model = SumModel(Gaussian, Exponential)
    # default dim 3 -> yaw, pitch, roll; default angle 0.0
    assert_angles(model, [0.0, 0.0, 0.0])


def test_empty_sum_has_zero_angles():
    model = SumModel()
    # pure nugget model: default dim 3, default angles 0.0
    assert_angles(model, [0.0, 0.0, 0.0])


def test_2d_default_is_single_zero_angle():
    model = SumModel(Gaussian, Exponential, dim=2)
    # 2D: only the rotation around the z-axis, default 0.0
    assert_angles(model, [0.0])


def test_2d_scalar_angle_is_kept_in_radians():
    model = SumModel(Gaussian, Exponential, dim=2, angles=0.7)
    # 0.7 rad given -> 0.7 rad returned
    assert_angles(model, [0.7])


def test_3d_full_angles_keep_yaw_pitch_roll_order():
    model = SumModel(Gaussian, Exponential, dim=3, angles=[0.1, 0.2, 0.3])
    # yaw=0.1, pitch=0.2, roll=0.3
    assert_angles(model, [0.1, 0.2, 0.3])


def test_empty_sum_accepts_explicit_angles():
    model = SumModel(dim=3, angles=[0.4, 0.5, 0.6])
    # given yaw, pitch, roll are returned
    assert_angles(model, [0.4, 0.5, 0.6])


def test_angles_default_to_those_of_instances_2d():
    first = Gaussian(dim=2, angles=0.9)
    second = Exponential(dim=2, angles=0.9)
    model = SumModel(first, second)
    # angles of the first given model: 0.9
    assert_angles(model, [0.9])


def test_angles_default_to_those_of_instances_3d():
    first = Gaussian(dim=3, angles=[0.3, 0.2, 0.1])
    second = Exponential(dim=3, angles=[0.3, 0.2, 0.1])
    model = SumModel(first, second)
    # angles of the first given model: [0.3, 0.2, 0.1]
    assert_angles(model, [0.3, 0.2, 0.1])


def test_instance_followed_by_nothing_else_passes_angles():
    model = SumModel(Gaussian(dim=2, angles=1.2))
    # angles of the only (first) model: 1.2
    assert_angles(model, [1.2])


def test_mismatching_sub_model_angles_are_rejected():
    first = Gaussian(dim=2, angles=0.2)
    second = Exponential(dim=2, angles=1.0)
    # 0.2 != 1.0, but angles of summed models need to match
    with pytest.raises(Exception):
        SumModel(first, second)


def test_sub_models_share_sum_model_angles():
    model = SumModel(Gaussian, Exponential, dim=3, angles=[0.1, 0.2, 0.3])
    # models of a sum need matching angles, equal to those of the sum
    for sub_model in model.models:
        np.testing.assert_allclose(sub_model.angles, [0.1, 0.2, 0.3])


def test_angles_unchanged_by_total_var_and_len_scale_reset():
    model = SumModel(Gaussian, Exponential, dim=2, angles=0.5)
    model.var = 4.0
    model.len_scale = 10.0
    # resetting only scales variances and length scales; angle stays 0.5
    assert_angles(model, [0.5])


def test_latlon_default_angles_are_zero():
    model = SumModel(Gaussian, Exponential, latlon=True)
    # no angles given -> default 0.0
    np.testing.assert_allclose(model.angles, 0.0)


def test_temporal_default_angles_are_zero():
    model = SumModel(Gaussian, Exponential, temporal=True, spatial_dim=2)
    # no angles given -> default 0.0
    np.testing.assert_allclose(model.angles, 0.0)


# LOOKS WRONG: "length scale of the sum model is the variance-weighted sum of the length scales", I would expect a weighted mean with weights var_i / var, because a plain sum of var_i * len_i has units of variance times length.
# LOOKS WRONG: opt_arg text names "length_scale_<i>" and "length_scales", I would expect "len_scale_<i>" and "len_scales", because those match the documented len_scale and len_scales names.
# LOOKS WRONG: anis_bounds is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because nugget_bounds already covers the nugget.
# NOT SETTLED: a scalar or two-element angles input in 3D has no stated padding; which of yaw, pitch and roll are filled, and are the rest zero?
# NOT SETTLED: with temporal=True the layout of angles is not stated; does its length follow dim or spatial_dim, and must entries involving time be zero?
