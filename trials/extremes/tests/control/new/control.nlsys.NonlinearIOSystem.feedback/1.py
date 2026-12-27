import numpy as np
import pytest
from control.nlsys import NonlinearIOSystem


def check(got, expected):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(expected, dtype=float),
        rtol=1e-12, atol=0)


def make_plant(dt=0):
    # state update: -a*x + 3*u ; output: 5*x ; default a = 2
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-params["a"] * x[0] + 3 * u[0]]),
        lambda t, x, u, params: np.array([5 * x[0]]),
        inputs=1, outputs=1, states=["alpha"], name="plant",
        params={"a": 2.0}, dt=dt)


def make_controller():
    # state update: -4*z + 7*v ; output: 11*z
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-4 * x[0] + 7 * u[0]]),
        lambda t, x, u, params: np.array([11 * x[0]]),
        inputs=1, outputs=1, states=["beta"], name="ctrl")


def make_integrator():
    # state update: 3*u ; output: 5*x
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([3 * u[0]]),
        lambda t, x, u, params: np.array([5 * x[0]]),
        inputs=1, outputs=1, states=1)


def state_positions(system):
    labels = system.state_labels
    i = next(k for k, s in enumerate(labels) if "alpha" in s)
    j = next(k for k, s in enumerate(labels) if "beta" in s)
    return i, j


def test_returns_nonlinear_system_with_expected_dimensions():
    closed = make_plant().feedback(make_controller())
    assert isinstance(closed, NonlinearIOSystem)
    assert closed.ninputs == 1
    assert closed.noutputs == 1
    assert closed.nstates == 2  # 1 plant state + 1 controller state


def test_default_is_unity_negative_feedback():
    closed = make_plant().feedback()
    # y = 5*0.5 = 2.5
    check(closed.output(0, [0.5], [1.0]), [2.5])
    # u = 1 - 2.5 = -1.5 ; dx = -2*0.5 + 3*(-1.5) = -5.5
    check(closed.dynamics(0, [0.5], [1.0]), [-5.5])


def test_positive_feedback_with_scalar_gain():
    closed = make_plant().feedback(4, sign=1)
    # y = 2.5 ; u = 1 + 4*2.5 = 11 ; dx = -1 + 33 = 32
    check(closed.output(0, [0.5], [1.0]), [2.5])
    check(closed.dynamics(0, [0.5], [1.0]), [32.0])


def test_sign_acts_as_gain_in_feedback_path():
    closed = make_plant().feedback(1, sign=-2.5)
    # u = 1 - 2.5*2.5 = -5.25 ; dx = -1 + 3*(-5.25) = -16.75
    check(closed.dynamics(0, [0.5], [1.0]), [-16.75])


@pytest.mark.parametrize("sign, dx_plant", [
    # y2 = 11*0.25 = 2.75
    (-1, -6.25),   # u1 = 1 - 2.75 = -1.75 ; -1 + 3*(-1.75) = -6.25
    (1, 10.25),    # u1 = 1 + 2.75 = 3.75 ; -1 + 3*3.75 = 10.25
])
def test_dynamic_system_in_feedback_path(sign, dx_plant):
    closed = make_plant().feedback(make_controller(), sign=sign)
    i, j = state_positions(closed)
    x = np.zeros(2)
    x[i], x[j] = 0.5, 0.25
    dx = closed.dynamics(0, x, [1.0])
    check(dx[i], dx_plant)
    # u2 = y1 = 2.5 ; -4*0.25 + 7*2.5 = 16.5
    check(dx[j], 16.5)
    # output is the forward system output: 5*0.5 = 2.5
    check(closed.output(0, x, [1.0]), [2.5])


def test_static_nonlinear_system_in_feedback_path():
    square = NonlinearIOSystem(
        None, lambda t, x, u, params: np.array([u[0] ** 2]),
        inputs=1, outputs=1)
    closed = make_plant().feedback(square)
    # y = 2.5 ; u = 1 - 2.5**2 = -5.25 ; dx = -1 - 15.75 = -16.75
    check(closed.dynamics(0, [0.5], [1.0]), [-16.75])
    check(closed.output(0, [0.5], [1.0]), [2.5])


def test_mimo_cross_coupled_feedback():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: np.array([u[0], 2 * u[1]]),
        lambda t, x, u, params: np.array([x[0], x[1]]),
        inputs=2, outputs=2, states=2)
    swap = NonlinearIOSystem(
        None, lambda t, x, u, params: np.array([u[1], 3 * u[0]]),
        inputs=2, outputs=2)
    closed = plant.feedback(swap)
    # y = [4, 5] ; y2 = [5, 12] ; u = [10-5, 20-12] = [5, 8]
    # dx = [5, 2*8] = [5, 16]
    check(closed.dynamics(0, [4.0, 5.0], [10.0, 20.0]), [5.0, 16.0])
    check(closed.output(0, [4.0, 5.0], [10.0, 20.0]), [4.0, 5.0])


def test_discrete_time_feedback():
    closed = make_plant(dt=0.1).feedback()
    assert closed.dt == 0.1
    # next x = -2*0.5 + 3*(1 - 2.5) = -5.5
    check(closed.dynamics(0, [0.5], [1.0]), [-5.5])


def test_very_small_signals():
    closed = make_plant().feedback()
    # y = 5e-12 ; u = 2e-12 - 5e-12 = -3e-12
    # dx = -2e-12 - 9e-12 = -11e-12
    check(closed.output(0, [1e-12], [2e-12]), [5e-12])
    check(closed.dynamics(0, [1e-12], [2e-12]), [-11e-12])


def test_very_large_signals():
    closed = make_plant().feedback()
    # y = 5e12 ; u = 2e12 - 5e12 = -3e12 ; dx = -2e12 - 9e12 = -11e12
    check(closed.output(0, [1e12], [2e12]), [5e12])
    check(closed.dynamics(0, [1e12], [2e12]), [-11e12])


def test_very_small_feedback_gain():
    closed = make_integrator().feedback(1e-12)
    # u = 0 - 1e-12*5 = -5e-12 ; dx = 3*(-5e-12) = -1.5e-11
    check(closed.dynamics(0, [1.0], [0.0]), [-1.5e-11])


def test_very_large_feedback_gain():
    closed = make_integrator().feedback(1e12)
    # u = 0 - 1e12*5 = -5e12 ; dx = 3*(-5e12) = -1.5e13
    check(closed.dynamics(0, [1.0], [0.0]), [-1.5e13])


def test_second_evaluation_with_new_state_and_input():
    closed = make_plant().feedback()
    # u = 1 - 2.5 = -1.5 ; dx = -1 - 4.5 = -5.5
    check(closed.dynamics(0, [0.5], [1.0]), [-5.5])
    # u = 4 - 10 = -6 ; dx = -4 - 18 = -22
    check(closed.dynamics(0, [2.0], [4.0]), [-22.0])
    check(closed.output(0, [2.0], [4.0]), [10.0])


def test_second_feedback_call_on_same_system():
    plant = make_plant()
    first = plant.feedback(1)
    second = plant.feedback(4)
    # second: u = 1 - 4*2.5 = -9 ; dx = -1 - 27 = -28
    check(second.dynamics(0, [0.5], [1.0]), [-28.0])
    # first: u = 1 - 2.5 = -1.5 ; dx = -5.5
    check(first.dynamics(0, [0.5], [1.0]), [-5.5])
    # open loop plant unchanged: dx = -1 + 3 = 2
    check(plant.dynamics(0, [0.5], [1.0]), [2.0])


def test_feedback_params_override_subsystem_defaults():
    plant = make_plant()
    closed = plant.feedback(params={"a": 7.0})
    # u = -1.5 ; dx = -7*0.5 + 3*(-1.5) = -8
    check(closed.dynamics(0, [0.5], [1.0]), [-8.0])


def test_params_at_evaluation_then_back_to_default():
    closed = make_plant().feedback()
    # dx = -10*0.5 + 3*(-1.5) = -9.5
    check(closed.dynamics(0, [0.5], [1.0], params={"a": 10.0}), [-9.5])
    # default a = 2: dx = -1 - 4.5 = -5.5
    check(closed.dynamics(0, [0.5], [1.0]), [-5.5])


# LOOKS WRONG: `other` is typed as `InputOutputSystem` but its default is 1, I would expect the type to also allow a scalar (or array) static gain, since the default is not an I/O system.

# NOT SETTLED: the order of the closed-loop state vector is not stated; are the states of `self` always first, followed by those of `other`?
