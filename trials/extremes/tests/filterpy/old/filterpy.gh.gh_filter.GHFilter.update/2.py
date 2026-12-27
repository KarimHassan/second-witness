import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=1e-12)


def test_first_documented_scalar_update():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    x, dx = f.update(z=1)
    # x_pred = 0 + 0*1 = 0; residual = 1 - 0 = 1
    assert x == approx(0.8)  # 0 + 0.8*1
    assert dx == approx(0.2)  # 0 + 0.2*1/1


def test_second_documented_update_with_overrides():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    f.update(z=1)
    x, dx = f.update(z=2, g=1, h=0.01)
    # x_pred = 0.8 + 0.2*1 = 1.0; residual = 2 - 1 = 1
    assert x == approx(2.0)  # 1.0 + 1*1
    assert dx == approx(0.21)  # 0.2 + 0.01*1/1


def test_documented_two_variable_update():
    f = GHFilter(x=np.array([0, 1]), dx=np.array([0, 0]), dt=1, g=0.8, h=0.02)
    x, dx = f.update(np.array([2, 4]))
    # x_pred = [0, 1]; residual = [2, 3]
    assert x == approx(np.array([1.6, 3.4]))  # [0+0.8*2, 1+0.8*3]
    assert dx == approx(np.array([0.04, 0.06]))  # [0.02*2, 0.02*3]


def test_non_unit_time_step_smaller_than_one():
    f = GHFilter(x=10.0, dx=2.0, dt=0.5, g=0.5, h=0.1)
    x, dx = f.update(15.0)
    # x_pred = 10 + 2*0.5 = 11; residual = 15 - 11 = 4
    assert x == approx(13.0)  # 11 + 0.5*4
    assert dx == approx(2.8)  # 2 + 0.1*4/0.5


def test_non_unit_time_step_larger_than_one():
    f = GHFilter(x=0.0, dx=1.0, dt=2.0, g=0.5, h=0.4)
    x, dx = f.update(6.0)
    # x_pred = 0 + 1*2 = 2; residual = 6 - 2 = 4
    assert x == approx(4.0)  # 2 + 0.5*4
    assert dx == approx(1.8)  # 1 + 0.4*4/2


def test_consecutive_updates_with_negative_residual():
    f = GHFilter(x=10.0, dx=2.0, dt=0.5, g=0.5, h=0.1)
    f.update(15.0)  # x = 13, dx = 2.8
    x, dx = f.update(12.0)
    # x_pred = 13 + 2.8*0.5 = 14.4; residual = 12 - 14.4 = -2.4
    assert x == approx(13.2)  # 14.4 + 0.5*(-2.4)
    assert dx == approx(2.32)  # 2.8 + 0.1*(-2.4)/0.5


def test_state_members_match_return_value():
    f = GHFilter(x=10.0, dx=2.0, dt=0.5, g=0.5, h=0.1)
    x, dx = f.update(15.0)
    # x = 11 + 0.5*4 = 13; dx = 2 + 0.1*4/0.5 = 2.8
    assert x == approx(13.0)
    assert dx == approx(2.8)
    assert f.x == approx(13.0)
    assert f.dx == approx(2.8)


def test_prediction_members_hold_values_before_measurement():
    f = GHFilter(x=10.0, dx=2.0, dt=0.5, g=0.5, h=0.1)
    f.update(15.0)
    assert f.x_prediction == approx(11.0)  # 10 + 2*0.5
    assert f.dx_prediction == approx(2.0)  # derivative before the measurement


def test_measurement_is_stored():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    f.update(3.5)
    assert f.z == approx(3.5)  # measurement passed into update()


def test_override_g_only_uses_stored_h():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    x, dx = f.update(10.0, g=0.5)
    # residual = 10
    assert x == approx(5.0)  # 0.5*10
    assert dx == approx(2.0)  # 0.2*10/1


def test_override_h_only_uses_stored_g():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    x, dx = f.update(10.0, h=0.5)
    # residual = 10
    assert x == approx(8.0)  # 0.8*10
    assert dx == approx(5.0)  # 0.5*10/1


def test_overrides_apply_to_one_update_only():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    f.update(1.0, g=1.0, h=0.5)  # x = 1*1 = 1; dx = 0.5*1 = 0.5
    assert f.g == approx(0.8)
    assert f.h == approx(0.2)
    x, dx = f.update(3.0)
    # x_pred = 1 + 0.5 = 1.5; residual = 3 - 1.5 = 1.5
    assert x == approx(2.7)  # 1.5 + 0.8*1.5
    assert dx == approx(0.8)  # 0.5 + 0.2*1.5


def test_zero_overrides_are_honored():
    f = GHFilter(x=1.0, dx=2.0, dt=3.0, g=0.8, h=0.2)
    x, dx = f.update(100.0, g=0.0, h=0.0)
    assert x == approx(7.0)  # prediction only: 1 + 2*3
    assert dx == approx(2.0)  # 2 + 0*residual/3


def test_array_state_with_non_unit_time_step():
    f = GHFilter(x=np.array([1.0, -2.0]), dx=np.array([4.0, -6.0]),
                 dt=0.5, g=0.5, h=0.25)
    x, dx = f.update(np.array([7.0, -1.0]))
    # x_pred = [1+4*0.5, -2-6*0.5] = [3, -5]; residual = [4, 4]
    assert x == approx(np.array([5.0, -3.0]))  # [3+0.5*4, -5+0.5*4]
    assert dx == approx(np.array([6.0, -4.0]))  # [4+0.25*4/0.5, -6+0.25*4/0.5]
    assert f.x_prediction == approx(np.array([3.0, -5.0]))
    assert f.dx_prediction == approx(np.array([4.0, -6.0]))


# LOOKS WRONG: update() lists the modified member as `residual`, but the class Attributes section calls it `y`; I would expect one name, so neither is tested.
# LOOKS WRONG: the class docs say x[1] and x[2] hold derivatives for order 1 and 2 filters, but GHFilter takes dx separately and its example treats x=array([0,1]) as two independent variables; that text seems to belong to a different class.
# LOOKS WRONG: the example `f.update(array([2,4])` is missing a closing parenthesis; I would expect `f.update(array([2,4]))`, because as written it is a syntax error.
