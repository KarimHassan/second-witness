import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter


def _residual(f):
    # The class docs call the residual `y`; the update() docs call it `residual`.
    return f.y if hasattr(f, "y") else f.residual


def test_constructor_stores_parameters():
    f = GHFilter(x=1.5, dx=-2.0, dt=0.5, g=0.8, h=0.2)
    assert f.x == pytest.approx(1.5)
    assert f.dx == pytest.approx(-2.0)
    assert f.dt == pytest.approx(0.5)
    assert f.g == pytest.approx(0.8)
    assert f.h == pytest.approx(0.2)


def test_first_documented_scalar_example():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    x, dx = f.update(z=1)
    # x_pred = 0 + 0*1 = 0; y = 1 - 0 = 1
    assert x == pytest.approx(0.8)   # 0 + 0.8*1
    assert dx == pytest.approx(0.2)  # 0 + 0.2*1/1


def test_second_documented_scalar_example_with_overrides():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)
    f.update(z=1)
    x, dx = f.update(z=2, g=1, h=0.01)
    # x_pred = 0.8 + 0.2*1 = 1.0; y = 2 - 1 = 1
    assert x == pytest.approx(2.0)    # 1.0 + 1*1
    assert dx == pytest.approx(0.21)  # 0.2 + 0.01*1/1


def test_documented_array_example():
    f = GHFilter(x=np.array([0, 1]), dx=np.array([0, 0]), dt=1, g=0.8, h=0.02)
    x, dx = f.update(np.array([2, 4]))
    # x_pred = [0, 1]; y = [2, 3]
    np.testing.assert_allclose(x, [1.6, 3.4])    # [0+0.8*2, 1+0.8*3]
    np.testing.assert_allclose(dx, [0.04, 0.06])  # [0.02*2, 0.02*3]


def test_time_step_larger_than_one():
    f = GHFilter(x=1.0, dx=3.0, dt=2.0, g=0.25, h=0.5)
    x, dx = f.update(z=3.0)
    # x_pred = 1 + 3*2 = 7; y = 3 - 7 = -4
    assert x == pytest.approx(6.0)   # 7 + 0.25*(-4)
    assert dx == pytest.approx(2.0)  # 3 + 0.5*(-4)/2


def test_time_step_smaller_than_one():
    f = GHFilter(x=10.0, dx=4.0, dt=0.5, g=0.5, h=0.1)
    x, dx = f.update(z=14.0)
    # x_pred = 10 + 4*0.5 = 12; y = 14 - 12 = 2
    assert x == pytest.approx(13.0)  # 12 + 0.5*2
    assert dx == pytest.approx(4.4)  # 4 + 0.1*2/0.5


def test_update_modifies_state_and_matches_return_value():
    f = GHFilter(x=10.0, dx=4.0, dt=0.5, g=0.5, h=0.1)
    result = f.update(z=14.0)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert f.x == pytest.approx(13.0)  # 12 + 0.5*2
    assert f.dx == pytest.approx(4.4)  # 4 + 0.1*2/0.5
    assert result[0] == pytest.approx(f.x)
    assert result[1] == pytest.approx(f.dx)


def test_predictions_residual_and_measurement_are_recorded():
    f = GHFilter(x=1.0, dx=3.0, dt=2.0, g=0.25, h=0.5)
    f.update(z=3.0)
    assert f.x_prediction == pytest.approx(7.0)   # 1 + 3*2
    assert f.dx_prediction == pytest.approx(3.0)  # derivative before z
    assert _residual(f) == pytest.approx(-4.0)    # 3 - 7
    assert f.z == pytest.approx(3.0)


def test_consecutive_updates_use_previous_state():
    f = GHFilter(x=0.0, dx=1.0, dt=1.0, g=0.5, h=0.5)

    x, dx = f.update(z=3.0)
    # x_pred = 1; y = 2
    assert x == pytest.approx(2.0)   # 1 + 0.5*2
    assert dx == pytest.approx(2.0)  # 1 + 0.5*2

    x, dx = f.update(z=2.0)
    # x_pred = 2 + 2 = 4; y = -2
    assert x == pytest.approx(3.0)   # 4 + 0.5*(-2)
    assert dx == pytest.approx(1.0)  # 2 + 0.5*(-2)


def test_override_g_only():
    f = GHFilter(x=0.0, dx=1.0, dt=1.0, g=0.5, h=0.2)
    x, dx = f.update(z=3.0, g=0.9)
    # x_pred = 1; y = 2
    assert x == pytest.approx(2.8)   # 1 + 0.9*2
    assert dx == pytest.approx(1.4)  # 1 + 0.2*2


def test_override_h_only():
    f = GHFilter(x=0.0, dx=1.0, dt=1.0, g=0.5, h=0.2)
    x, dx = f.update(z=3.0, h=0.6)
    # x_pred = 1; y = 2
    assert x == pytest.approx(2.0)   # 1 + 0.5*2
    assert dx == pytest.approx(2.2)  # 1 + 0.6*2


def test_zero_overrides_are_honoured():
    f = GHFilter(x=0.0, dx=1.0, dt=1.0, g=0.5, h=0.2)
    x, dx = f.update(z=3.0, g=0.0, h=0.0)
    # x_pred = 1; y = 2
    assert x == pytest.approx(1.0)   # 1 + 0*2
    assert dx == pytest.approx(1.0)  # 1 + 0*2


def test_override_applies_to_one_update_only():
    f = GHFilter(x=0.0, dx=1.0, dt=1.0, g=0.5, h=0.2)
    f.update(z=3.0, g=0.9, h=0.6)
    # x = 1 + 0.9*2 = 2.8; dx = 1 + 0.6*2 = 2.2
    assert f.g == pytest.approx(0.5)
    assert f.h == pytest.approx(0.2)

    x, dx = f.update(z=7.0)
    # x_pred = 2.8 + 2.2 = 5; y = 2
    assert x == pytest.approx(6.0)   # 5 + 0.5*2
    assert dx == pytest.approx(2.6)  # 2.2 + 0.2*2


def test_array_state_with_non_unit_time_step():
    f = GHFilter(x=np.array([1.0, -2.0]), dx=np.array([2.0, 4.0]),
                 dt=0.5, g=0.5, h=0.25)
    x, dx = f.update(np.array([4.0, -2.0]))
    # x_pred = [1+2*0.5, -2+4*0.5] = [2, 0]; y = [2, -2]
    np.testing.assert_allclose(f.x_prediction, [2.0, 0.0])
    np.testing.assert_allclose(f.dx_prediction, [2.0, 4.0])
    np.testing.assert_allclose(_residual(f), [2.0, -2.0])
    np.testing.assert_allclose(x, [3.0, -1.0])  # [2+0.5*2, 0+0.5*(-2)]
    np.testing.assert_allclose(dx, [3.0, 3.0])  # [2+0.25*2/0.5, 4+0.25*(-2)/0.5]


# LOOKS WRONG: update() lists the residual as a modified member named `residual`, but the class Attributes list calls it `y`; one name should be documented.
# LOOKS WRONG: `x` is described as holding value, first and second derivative in x[0], x[1], x[2], but I would expect independent tracked variables, since a g-h filter keeps the derivative in `dx` and the array example treats the elements as independent.
# LOOKS WRONG: the `x` parameter text mentions `x0` and "order > 0", but the constructor has neither an `x0` nor an order argument, and `dx` is passed explicitly.
# LOOKS WRONG: the example `f.update(array([2,4])` is missing a closing parenthesis and would raise a SyntaxError.
