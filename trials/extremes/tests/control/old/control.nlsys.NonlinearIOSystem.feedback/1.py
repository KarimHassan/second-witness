import numpy as np
import pytest

from control.nlsys import NonlinearIOSystem


def cubic_plant():
    # dx = -x^3 + u, y = 2x
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-x[0]**3 + u[0]]),
        lambda t, x, u, params: np.array([2 * x[0]]),
        inputs=1, outputs=1, states=1)


def lag_controller():
    # dz = -z + v, y = 3z
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-x[0] + u[0]]),
        lambda t, x, u, params: np.array([3 * x[0]]),
        inputs=1, outputs=1, states=1)


def check_two_state_dynamics(sys, x1, x2, r, dx1, dx2):
    # The state order is not documented, so accept either consistent order.
    forward = sys.dynamics(0, np.array([x1, x2]), np.array([r]))
    if np.allclose(forward, [dx1, dx2]):
        return
    reverse = sys.dynamics(0, np.array([x2, x1]), np.array([r]))
    np.testing.assert_allclose(reverse, [dx2, dx1])


def test_returns_nonlinear_system_with_expected_dimensions():
    closed = cubic_plant().feedback(lag_controller())
    assert isinstance(closed, NonlinearIOSystem)
    assert closed.ninputs == 1
    assert closed.noutputs == 1
    assert closed.nstates == 2  # 1 + 1


def test_default_is_unity_negative_feedback():
    closed = cubic_plant().feedback()
    x, r = np.array([1.0]), np.array([5.0])
    # y = 2*1 = 2; u = 5 - 2 = 3; dx = -1 + 3 = 2
    np.testing.assert_allclose(closed.dynamics(0, x, r), [2.0])
    np.testing.assert_allclose(closed.output(0, x, r), [2.0])


@pytest.mark.parametrize("sign, expected_dx", [
    (1, 6.0),     # u = 5 + 1*2 = 7; dx = -1 + 7 = 6
    (-1, 2.0),    # u = 5 - 1*2 = 3; dx = -1 + 3 = 2
    (-0.5, 3.0),  # u = 5 - 0.5*2 = 4; dx = -1 + 4 = 3
    (0, 4.0),     # u = 5 + 0 = 5; dx = -1 + 5 = 4
])
def test_sign_is_gain_in_feedback_path(sign, expected_dx):
    closed = cubic_plant().feedback(sign=sign)
    dx = closed.dynamics(0, np.array([1.0]), np.array([5.0]))
    np.testing.assert_allclose(dx, [expected_dx])


def test_dynamic_system_in_negative_feedback_path():
    closed = cubic_plant().feedback(lag_controller())
    # y = 2*1 = 2; u = 5 - 3*0.5 = 3.5
    # dx = -1 + 3.5 = 2.5; dz = -0.5 + 2 = 1.5
    check_two_state_dynamics(closed, 1.0, 0.5, 5.0, 2.5, 1.5)


def test_dynamic_system_in_positive_feedback_path():
    closed = cubic_plant().feedback(lag_controller(), sign=1)
    # u = 5 + 3*0.5 = 6.5; dx = -1 + 6.5 = 5.5; dz = -0.5 + 2 = 1.5
    check_two_state_dynamics(closed, 1.0, 0.5, 5.0, 5.5, 1.5)


def test_forward_system_with_direct_feedthrough():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: np.array([-x[0] + u[0]]),
        lambda t, x, u, params: np.array([x[0] + 2 * u[0]]),
        inputs=1, outputs=1, states=1)
    other = NonlinearIOSystem(
        lambda t, x, u, params: np.array([-x[0] + u[0]]),
        lambda t, x, u, params: np.array([x[0]]),
        inputs=1, outputs=1, states=1)
    closed = plant.feedback(other)
    # x = 1, z = 3, r = 5: u = 5 - 3 = 2; y = 1 + 2*2 = 5
    # dx = -1 + 2 = 1; dz = -3 + 5 = 2
    check_two_state_dynamics(closed, 1.0, 3.0, 5.0, 1.0, 2.0)


def test_mimo_static_nonlinear_feedback():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: -x + u,
        lambda t, x, u, params: x,
        inputs=2, outputs=2, states=2)
    other = NonlinearIOSystem(
        None,
        lambda t, x, u, params: np.array([u[0] * u[1], 3 * u[1]]),
        inputs=2, outputs=2)
    closed = plant.feedback(other)
    x, r = np.array([1.0, 2.0]), np.array([10.0, 20.0])
    # feedback = [1*2, 3*2] = [2, 6]; u = [8, 14]
    # dx = [-1 + 8, -2 + 14] = [7, 12]; y = x
    np.testing.assert_allclose(closed.dynamics(0, x, r), [7.0, 12.0])
    np.testing.assert_allclose(closed.output(0, x, r), [1.0, 2.0])


def test_non_square_interconnection():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: np.array([u[0]]),
        lambda t, x, u, params: np.array([x[0], x[0]**2]),
        inputs=1, outputs=2, states=1)
    other = NonlinearIOSystem(
        None,
        lambda t, x, u, params: np.array([u[0] + 10 * u[1]]),
        inputs=2, outputs=1)
    closed = plant.feedback(other)
    assert closed.ninputs == 1
    assert closed.noutputs == 2
    x, r = np.array([2.0]), np.array([50.0])
    # y = [2, 4]; feedback = 2 + 40 = 42; dx = 50 - 42 = 8
    np.testing.assert_allclose(closed.dynamics(0, x, r), [8.0])
    np.testing.assert_allclose(closed.output(0, x, r), [2.0, 4.0])


def test_discrete_time_feedback():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: np.array([0.5 * x[0] + u[0]]),
        lambda t, x, u, params: np.array([x[0]]),
        inputs=1, outputs=1, states=1, dt=True)
    closed = plant.feedback()
    assert closed.dt is True
    # u = 3 - 2 = 1; x+ = 0.5*2 + 1 = 2
    np.testing.assert_allclose(
        closed.dynamics(0, np.array([2.0]), np.array([3.0])), [2.0])


def parameter_plant():
    # dx = -a*x + u, y = x, with default a = 1
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-params['a'] * x[0] + u[0]]),
        lambda t, x, u, params: np.array([x[0]]),
        inputs=1, outputs=1, states=1, params={'a': 1.0})


def test_individual_system_params_used_by_default():
    closed = parameter_plant().feedback()
    # u = 5 - 1 = 4; dx = -1*1 + 4 = 3
    np.testing.assert_allclose(
        closed.dynamics(0, np.array([1.0]), np.array([5.0])), [3.0])


def test_overall_params_override_individual_defaults():
    closed = parameter_plant().feedback(params={'a': 4.0})
    # u = 5 - 1 = 4; dx = -4*1 + 4 = 0
    np.testing.assert_allclose(
        closed.dynamics(0, np.array([1.0]), np.array([5.0])), [0.0])


# LOOKS WRONG: `other` is documented as an `InputOutputSystem`, but its default is the number 1; I would expect the type to also allow a scalar or array gain, since the two statements conflict.

# NOT SETTLED: the order of the closed-loop state vector is not stated; are the states of `self` first, followed by those of `other`?
# NOT SETTLED: a scalar `other` with a multivariable system could mean an identity gain or a gain on every channel pair; which is intended, including for the default of 1?
