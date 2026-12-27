import numpy as np
import pytest

from control.nlsys import NonlinearIOSystem


def make_plant(a=2.0, c=1.0, dt=0):
    # xdot (or x[k+1]) = -a*x + u, y = c*x
    def upd(t, x, u, params):
        return np.array([-params.get("a", a) * x[0] + u[0]])

    def out(t, x, u, params):
        return np.array([c * x[0]])

    return NonlinearIOSystem(
        upd, out, inputs=1, outputs=1, states=1, params={"a": a}, dt=dt)


def make_static(gain):
    gain = np.atleast_2d(np.array(gain, dtype=float))

    def out(t, x, u, params):
        return gain @ u

    return NonlinearIOSystem(
        None, out, inputs=gain.shape[1], outputs=gain.shape[0])


def test_returns_nonlinear_system_with_expected_dimensions():
    sys = make_plant().feedback(make_plant())
    assert isinstance(sys, NonlinearIOSystem)
    assert sys.ninputs == 1  # external input of the forward system
    assert sys.noutputs == 1  # output of the forward system
    assert sys.nstates == 2  # 1 + 1


def test_default_is_unity_negative_feedback():
    sys = make_plant(a=2.0, c=4.0).feedback()
    x, r = np.array([3.0]), np.array([5.0])
    # y = 4*3 = 12; u = 5 - 1*12 = -7; xdot = -2*3 + (-7) = -13
    np.testing.assert_allclose(sys.dynamics(0, x, r), [-13.0])
    # y = 4*3 = 12
    np.testing.assert_allclose(sys.output(0, x, r), [12.0])


@pytest.mark.parametrize("sign, expected", [
    (-1, -25.0),  # u = 5 - 2*12 = -19; xdot = -6 - 19 = -25
    (1, 23.0),    # u = 5 + 2*12 = 29; xdot = -6 + 29 = 23
    (0.5, 11.0),  # u = 5 + 0.5*2*12 = 17; xdot = -6 + 17 = 11
    (0, -1.0),    # u = 5; xdot = -6 + 5 = -1
])
def test_sign_is_gain_in_feedback_path(sign, expected):
    sys = make_plant(a=2.0, c=4.0).feedback(2, sign=sign)
    x, r = np.array([3.0]), np.array([5.0])
    np.testing.assert_allclose(sys.dynamics(0, x, r), [expected])
    # y = 4*3 = 12
    np.testing.assert_allclose(sys.output(0, x, r), [12.0])


def test_static_system_in_feedback_path():
    sys = make_plant(a=2.0, c=4.0).feedback(make_static(3.0))
    x, r = np.array([3.0]), np.array([5.0])
    # y = 12; u = 5 - 3*12 = -31; xdot = -6 - 31 = -37
    np.testing.assert_allclose(sys.dynamics(0, x, r), [-37.0])
    np.testing.assert_allclose(sys.output(0, x, r), [12.0])


def test_dynamic_feedback_system_poles_and_dc_gain():
    plant = make_plant(a=1.0)

    def upd(t, z, u, params):
        return np.array([-2.0 * z[0] + u[0]])

    def out(t, z, u, params):
        return np.array([3.0 * z[0]])

    ctrl = NonlinearIOSystem(upd, out, inputs=1, outputs=1, states=1)
    sys = plant.feedback(ctrl)
    lin = sys.linearize(np.zeros(2), np.zeros(1))

    # xdot = -x - 3z + r; zdot = x - 2z
    # A = [[-1, -3], [1, -2]]: char. poly s^2 + 3s + 5
    np.testing.assert_allclose(np.poly(lin.A), [1.0, 3.0, 5.0], rtol=1e-4)
    # steady state: z = x/2, x = r - 3x/2, so y/r = 2/5 = 0.4
    dc = lin.D - lin.C @ np.linalg.solve(lin.A, lin.B)
    np.testing.assert_allclose(dc, [[0.4]], rtol=1e-4)


def test_nonlinear_forward_and_feedback_functions():
    def upd(t, x, u, params):
        return np.array([np.sin(x[0]) + u[0] ** 2])

    def out(t, x, u, params):
        return np.array([x[0] ** 2])

    def fb_out(t, x, u, params):
        return np.array([u[0] ** 3])

    plant = NonlinearIOSystem(upd, out, inputs=1, outputs=1, states=1)
    fb = NonlinearIOSystem(None, fb_out, inputs=1, outputs=1)
    sys = plant.feedback(fb)
    x, r = np.array([2.0]), np.array([10.0])
    # y = 2^2 = 4; u = 10 - 4^3 = -54; xdot = sin(2) + (-54)^2 = sin(2) + 2916
    np.testing.assert_allclose(sys.dynamics(0, x, r), [np.sin(2.0) + 2916.0])
    np.testing.assert_allclose(sys.output(0, x, r), [4.0])


def test_time_is_passed_to_feedback_system():
    def fb_out(t, x, u, params):
        return np.array([t * u[0]])

    fb = NonlinearIOSystem(None, fb_out, inputs=1, outputs=1)
    sys = make_plant(a=2.0).feedback(fb)
    # y = 3; u = 5 - 4*3 = -7; xdot = -6 - 7 = -13
    np.testing.assert_allclose(
        sys.dynamics(4.0, np.array([3.0]), np.array([5.0])), [-13.0])


def test_nonsquare_mimo_feedback():
    def upd(t, x, u, params):
        return np.array([u[0], u[1]])

    def out(t, x, u, params):
        return np.array([x[0] + 2.0 * x[1]])

    plant = NonlinearIOSystem(upd, out, inputs=2, outputs=1, states=2)
    sys = plant.feedback(make_static([[3.0], [4.0]]))
    assert sys.ninputs == 2
    assert sys.noutputs == 1
    x, r = np.array([1.0, 2.0]), np.array([10.0, 20.0])
    # y = 1 + 2*2 = 5; u = [10 - 3*5, 20 - 4*5] = [-5, 0]
    np.testing.assert_allclose(sys.dynamics(0, x, r), [-5.0, 0.0])
    np.testing.assert_allclose(sys.output(0, x, r), [5.0])


def test_individual_system_params_used_by_default():
    sys = make_plant(a=7.0).feedback()
    # y = 3; u = 5 - 3 = 2; xdot = -7*3 + 2 = -19
    np.testing.assert_allclose(
        sys.dynamics(0, np.array([3.0]), np.array([5.0])), [-19.0])


def test_params_override_individual_defaults():
    sys = make_plant(a=2.0).feedback(params={"a": 10.0})
    # y = 3; u = 5 - 3 = 2; xdot = -10*3 + 2 = -28
    np.testing.assert_allclose(
        sys.dynamics(0, np.array([3.0]), np.array([5.0])), [-28.0])


def test_params_reach_feedback_system():
    def fb_out(t, x, u, params):
        return np.array([params["k"] * u[0]])

    fb = NonlinearIOSystem(
        None, fb_out, inputs=1, outputs=1, params={"k": 1.0})
    sys = make_plant(a=2.0).feedback(fb, params={"k": 6.0})
    # y = 3; u = 5 - 6*3 = -13; xdot = -6 - 13 = -19
    np.testing.assert_allclose(
        sys.dynamics(0, np.array([3.0]), np.array([5.0])), [-19.0])


def test_discrete_time_feedback():
    sys = make_plant(a=2.0, c=4.0, dt=0.1).feedback()
    assert sys.dt == 0.1
    # y = 12; u = 5 - 12 = -7; x[k+1] = -6 - 7 = -13
    np.testing.assert_allclose(
        sys.dynamics(0, np.array([3.0]), np.array([5.0])), [-13.0])


def test_original_system_is_not_modified():
    plant = make_plant(a=2.0, c=4.0)
    plant.feedback(2)
    # open loop: xdot = -2*3 + 5 = -1
    np.testing.assert_allclose(
        plant.dynamics(0, np.array([3.0]), np.array([5.0])), [-1.0])

# NOT SETTLED: the order of the combined state vector is not stated; are the states of `self` always first, followed by those of `other`?
# NOT SETTLED: when both systems have direct feedthrough, should the algebraic loop be solved or rejected?
