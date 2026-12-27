import numpy as np
import pytest

from control.nlsys import NonlinearIOSystem


def check(got, expected):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float).ravel(), expected, rtol=1e-6, atol=0)


def make_plant(dt=0):
    # state update: -a*x + 3*u ; output: 4*x ; default a = 2
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-params["a"] * x[0] + 3.0 * u[0]]),
        lambda t, x, u, params: np.array([4.0 * x[0]]),
        inputs=1, outputs=1, states=["xp"], params={"a": 2.0},
        name="plant", dt=dt)


def test_default_is_unity_negative_feedback():
    closed = make_plant().feedback()
    # y = 4*1 = 4; e = 7 - 4 = 3; dx = -2*1 + 3*3 = 7
    check(closed.dynamics(0, [1.0], [7.0]), [7.0])
    # y = 4*1 = 4
    check(closed.output(0, [1.0], [7.0]), [4.0])


def test_result_is_nonlinear_system_with_same_dimensions():
    closed = make_plant().feedback(5)
    assert isinstance(closed, NonlinearIOSystem)
    assert closed.ninputs == 1
    assert closed.noutputs == 1
    assert closed.nstates == 1


@pytest.mark.parametrize("sign, expected", [
    (-1, -41.0),    # e = 7 - 5*4 = -13; dx = -2 + 3*(-13) = -41
    (1, 79.0),      # e = 7 + 5*4 = 27; dx = -2 + 3*27 = 79
    (-2.5, -131.0), # e = 7 - 2.5*5*4 = -43; dx = -2 + 3*(-43) = -131
    (0.5, 49.0),    # e = 7 + 0.5*5*4 = 17; dx = -2 + 3*17 = 49
])
def test_scalar_gain_and_sign(sign, expected):
    closed = make_plant().feedback(5, sign=sign)
    check(closed.dynamics(0, [1.0], [7.0]), [expected])
    # output is the plant output: 4*1 = 4
    check(closed.output(0, [1.0], [7.0]), [4.0])


def test_very_small_signals():
    closed = make_plant().feedback(5)
    # y = 4e-12; e = 7e-12 - 5*4e-12 = -13e-12
    # dx = -2*1e-12 + 3*(-13e-12) = -41e-12
    check(closed.dynamics(0, [1e-12], [7e-12]), [-41e-12])
    check(closed.output(0, [1e-12], [7e-12]), [4e-12])


def test_very_large_signals():
    closed = make_plant().feedback(5)
    # y = 4e12; e = 7e12 - 5*4e12 = -13e12
    # dx = -2e12 + 3*(-13e12) = -41e12
    check(closed.dynamics(0, [1e12], [7e12]), [-41e12])
    check(closed.output(0, [1e12], [7e12]), [4e12])


def test_nonlinear_plant_with_nonlinear_static_feedback():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: np.array([-x[0] ** 3 + u[0]]),
        lambda t, x, u, params: np.array([x[0] ** 2]),
        inputs=1, outputs=1, states=1, name="plant")
    sensor = NonlinearIOSystem(
        None,
        lambda t, x, u, params: np.array([u[0] ** 2 + 1.0]),
        inputs=1, outputs=1, states=0, name="sensor")
    closed = plant.feedback(sensor)
    # y = 2**2 = 4; y2 = 4**2 + 1 = 17; e = 20 - 17 = 3
    # dx = -2**3 + 3 = -5
    check(closed.dynamics(0, [2.0], [20.0]), [-5.0])
    check(closed.output(0, [2.0], [20.0]), [4.0])


def test_dynamic_system_in_feedback_path():
    ctrl = NonlinearIOSystem(
        lambda t, z, u, params: np.array([-z[0] + u[0]]),
        lambda t, z, u, params: np.array([2.0 * z[0]]),
        inputs=1, outputs=1, states=["zc"], name="ctrl")
    closed = make_plant().feedback(ctrl)
    assert closed.nstates == 2
    labels = closed.state_labels
    ip = next(i for i, s in enumerate(labels) if s.endswith("xp"))
    ic = next(i for i, s in enumerate(labels) if s.endswith("zc"))
    x = np.zeros(2)
    x[ip], x[ic] = 1.0, 0.5
    dx = np.asarray(closed.dynamics(0, x, [7.0])).ravel()
    # y2 = 2*0.5 = 1; e = 7 - 1 = 6; dxp = -2*1 + 3*6 = 16
    # dzc = -0.5 + y = -0.5 + 4 = 3.5
    check([dx[ip], dx[ic]], [16.0, 3.5])
    check(closed.output(0, x, [7.0]), [4.0])


def test_mimo_feedback():
    plant = NonlinearIOSystem(
        lambda t, x, u, params: np.array([-x[0] + u[0], -2.0 * x[1] + u[1]]),
        lambda t, x, u, params: np.array([x[0], x[1]]),
        inputs=2, outputs=2, states=2, name="plant")
    gain = NonlinearIOSystem(
        None,
        lambda t, x, u, params: np.array(
            [u[0] + 2.0 * u[1], 3.0 * u[0] + 4.0 * u[1]]),
        inputs=2, outputs=2, states=0, name="gain")
    closed = plant.feedback(gain)
    # y = [1, 2]; y2 = [1 + 4, 3 + 8] = [5, 11]; e = [10-5, 20-11] = [5, 9]
    # dx = [-1 + 5, -4 + 9] = [4, 5]
    check(closed.dynamics(0, [1.0, 2.0], [10.0, 20.0]), [4.0, 5.0])
    check(closed.output(0, [1.0, 2.0], [10.0, 20.0]), [1.0, 2.0])


def test_discrete_time_feedback():
    closed = make_plant(dt=True).feedback(5)
    assert closed.dt is True
    # next x = -2*1 + 3*(7 - 5*4) = -41
    check(closed.dynamics(0, [1.0], [7.0]), [-41.0])


def test_feedback_params_override_system_defaults():
    plant = make_plant()
    closed = plant.feedback(5, params={"a": 10.0})
    # dx = -10*1 + 3*(7 - 20) = -49
    check(closed.dynamics(0, [1.0], [7.0]), [-49.0])
    # original plant keeps a = 2: dx = -2*1 + 3*7 = 19
    check(plant.dynamics(0, [1.0], [7.0]), [19.0])


def test_second_call_with_new_input_and_state():
    closed = make_plant().feedback(5)
    # dx = -2 + 3*(7 - 20) = -41
    check(closed.dynamics(0, [1.0], [7.0]), [-41.0])
    # dx = -2 + 3*(30 - 20) = 28
    check(closed.dynamics(0, [1.0], [30.0]), [28.0])
    # y = 8; dx = -4 + 3*(30 - 40) = -34
    check(closed.dynamics(0, [2.0], [30.0]), [-34.0])
    check(closed.output(0, [2.0], [30.0]), [8.0])


def test_second_feedback_on_same_plant():
    plant = make_plant()
    first = plant.feedback(5)
    # dx = -2 + 3*(7 - 20) = -41
    check(first.dynamics(0, [1.0], [7.0]), [-41.0])
    second = plant.feedback(2)
    # dx = -2 + 3*(7 - 8) = -5
    check(second.dynamics(0, [1.0], [7.0]), [-5.0])
    # first interconnection is unaffected
    check(first.dynamics(0, [1.0], [7.0]), [-41.0])


# LOOKS WRONG: `other` is documented as `InputOutputSystem`, but its default is the number 1; I would expect the type to include a scalar or array gain.

# NOT SETTLED: the order of the closed-loop states is not stated; are the states of `self` always followed by those of `other`?
