import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def check_update(f, z, x, dx, **gains):
    got_x, got_dx = f.update(z, **gains)
    check(got_x, x)
    check(got_dx, dx)
    check(f.x, x)
    check(f.dx, dx)


def test_scalar_documented_example():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    # prediction 0 + 0*1 = 0; residual 1; x = 0.8*1; dx = 0.2*1/1
    check_update(f, 1, 0.8, 0.2)
    # prediction 0.8 + 0.2 = 1; residual 1; x = 1 + 1*1 = 2; dx = 0.2 + 0.01*1 = 0.21
    check_update(f, 2, 2.0, 0.21, g=1, h=0.01)


def test_array_documented_example():
    f = GHFilter(x=np.array([0, 1]), dx=np.array([0, 0]), dt=1, g=0.8, h=0.02)
    # residual [2, 3]; x = [0 + 0.8*2, 1 + 0.8*3]; dx = [0.02*2, 0.02*3]
    check_update(f, np.array([2, 4]), [1.6, 3.4], [0.04, 0.06])


def test_non_unit_time_step_predictions_and_measurement():
    f = GHFilter(x=10.0, dx=4.0, dt=0.5, g=0.6, h=0.3)
    # prediction 10 + 4*0.5 = 12; residual 15 - 12 = 3
    # x = 12 + 0.6*3 = 13.8; dx = 4 + 0.3*3/0.5 = 5.8
    check_update(f, 15.0, 13.8, 5.8)
    check(f.x_prediction, 12.0)  # 10 + 4*0.5
    check(f.dx_prediction, 4.0)  # derivative before the measurement
    check(f.z, 15.0)


def test_negative_residual():
    f = GHFilter(x=5.0, dx=1.0, dt=2.0, g=0.5, h=0.4)
    # prediction 5 + 1*2 = 7; residual 3 - 7 = -4
    # x = 7 + 0.5*(-4) = 5; dx = 1 + 0.4*(-4)/2 = 0.2
    check_update(f, 3.0, 5.0, 0.2)


def test_very_small_values():
    f = GHFilter(x=1e-12, dx=2e-12, dt=0.5, g=0.8, h=0.2)
    # prediction 1e-12 + 2e-12*0.5 = 2e-12; residual 5e-12 - 2e-12 = 3e-12
    # x = 2e-12 + 0.8*3e-12 = 4.4e-12; dx = 2e-12 + 0.2*3e-12/0.5 = 3.2e-12
    check_update(f, 5e-12, 4.4e-12, 3.2e-12)


def test_very_large_values():
    f = GHFilter(x=1e12, dx=2e12, dt=0.5, g=0.8, h=0.2)
    # prediction 1e12 + 2e12*0.5 = 2e12; residual 5e12 - 2e12 = 3e12
    # x = 2e12 + 0.8*3e12 = 4.4e12; dx = 2e12 + 0.2*3e12/0.5 = 3.2e12
    check_update(f, 5e12, 4.4e12, 3.2e12)


def test_tiny_time_step_gives_large_derivative():
    f = GHFilter(x=0.0, dx=0.0, dt=1e-12, g=0.8, h=0.2)
    # x = 0.8*10 = 8; dx = 0.2*10/1e-12 = 2e12
    check_update(f, 10.0, 8.0, 2e12)


def test_huge_time_step_gives_small_derivative():
    f = GHFilter(x=0.0, dx=0.0, dt=1e12, g=0.8, h=0.2)
    # x = 0.8*10 = 8; dx = 0.2*10/1e12 = 2e-12
    check_update(f, 10.0, 8.0, 2e-12)


def test_gain_override_applies_to_one_update_only():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    # x = 0.5*4 = 2; dx = 0.1*4 = 0.4
    check_update(f, 4.0, 2.0, 0.4, g=0.5, h=0.1)
    assert f.g == 0.8
    assert f.h == 0.2
    # prediction 2 + 0.4 = 2.4; residual 5 - 2.4 = 2.6
    # x = 2.4 + 0.8*2.6 = 4.48; dx = 0.4 + 0.2*2.6 = 0.92
    check_update(f, 5.0, 4.48, 0.92)


def test_zero_gain_override_is_honored():
    f = GHFilter(x=1.0, dx=2.0, dt=1.0, g=0.8, h=0.2)
    # prediction 3; g = 0 so x = 3; h = 0 so dx = 2
    check_update(f, 10.0, 3.0, 2.0, g=0.0, h=0.0)


def test_second_call_with_new_measurement_matches_new_object():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    f.update(1.0)
    fresh = GHFilter(x=0.8, dx=0.2, dt=1.0, g=0.8, h=0.2)
    # prediction 0.8 + 0.2 = 1; residual 6 - 1 = 5
    # x = 1 + 0.8*5 = 5; dx = 0.2 + 0.2*5 = 1.2
    check_update(f, 6.0, 5.0, 1.2)
    check_update(fresh, 6.0, 5.0, 1.2)
    check(f.x_prediction, 1.0)  # 0.8 + 0.2*1
    check(f.dx_prediction, 0.2)
    check(f.z, 6.0)


# LOOKS WRONG: update() lists the modified member `residual`, but the class attributes call the residual `y`; I would expect one name, so neither is tested.
# LOOKS WRONG: the class text says x[1] and x[2] hold derivatives and refers to "order" and x0, but a g-h filter keeps the derivative in `dx` and has no order or second derivative; this text seems to belong to another filter.
# LOOKS WRONG: the example `f.update(array([2,4])` is missing a closing parenthesis; I would expect `f.update(array([2,4]))`.
