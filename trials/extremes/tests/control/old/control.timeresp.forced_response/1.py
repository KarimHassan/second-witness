import numpy as np
import pytest

import control as ct
from control.timeresp import forced_response


def integrator():
    # dx/dt = u, y = x
    return ct.ss([[0]], [[1]], [[1]], [[0]])


def lag():
    # dx/dt = -x + u, y = x
    return ct.ss([[-1]], [[1]], [[1]], [[0]])


def discrete(dt=0.1):
    # x[k+1] = 0.5 x[k] + u[k], y[k] = x[k]
    return ct.ss([[0.5]], [[1]], [[1]], [[0]], dt)


def mimo():
    # two independent integrators: dx/dt = u, y = x
    return ct.ss(np.zeros((2, 2)), np.eye(2), np.eye(2), np.zeros((2, 2)))


def test_integrator_constant_scalar_input():
    t = np.linspace(0, 2, 5)
    resp = forced_response(integrator(), t, 1.0)
    np.testing.assert_allclose(resp.time, t)
    # y(t) = integral of 1 = t
    np.testing.assert_allclose(resp.outputs, t, atol=1e-10)
    # the scalar input is expanded to a constant array
    np.testing.assert_allclose(np.squeeze(resp.inputs), np.ones(5))


def test_lag_step_response():
    t = np.linspace(0, 3, 7)
    resp = forced_response(lag(), t, np.ones_like(t))
    # y(t) = 1 - exp(-t)
    np.testing.assert_allclose(resp.outputs, 1 - np.exp(-t), atol=1e-10)


def test_lag_ramp_input_uses_linear_interpolation():
    t = np.linspace(0, 4, 5)
    resp = forced_response(lag(), t, t)
    # u(t) = t is exactly piecewise linear: y(t) = t - 1 + exp(-t)
    np.testing.assert_allclose(resp.outputs, t - 1 + np.exp(-t), atol=1e-10)


@pytest.mark.parametrize("u", [0, None])
def test_zero_input_free_response(u):
    t = np.linspace(0, 2, 9)
    resp = forced_response(lag(), t, u, 2.0)
    # y(t) = 2 exp(-t)
    np.testing.assert_allclose(resp.outputs, 2 * np.exp(-t), atol=1e-10)


def test_oscillator_initial_state_vector():
    sys = ct.ss([[0, 1], [-1, 0]], [[0], [1]], [[1, 0]], [[0]])
    t = np.linspace(0, np.pi, 11)
    resp = forced_response(sys, t, initial_state=[1, 0])
    # x1 = cos t, x2 = -sin t, y = x1
    np.testing.assert_allclose(resp.outputs, np.cos(t), atol=1e-10)
    np.testing.assert_allclose(
        resp.states, np.vstack([np.cos(t), -np.sin(t)]), atol=1e-10)


def test_scalar_initial_state_fills_all_states():
    t = np.linspace(0, 1, 3)
    resp = forced_response(mimo(), t, initial_state=3.0)
    # zero input and A = 0: both states remain at 3
    np.testing.assert_allclose(resp.states, np.full((2, 3), 3.0))
    np.testing.assert_allclose(resp.outputs, np.full((2, 3), 3.0))


def test_direct_feedthrough():
    sys = ct.ss([[0]], [[1]], [[1]], [[2]])
    t = np.linspace(0, 2, 5)
    resp = forced_response(sys, t, 1.0)
    # y = x + 2u = t + 2
    np.testing.assert_allclose(resp.outputs, t + 2, atol=1e-10)


def test_keyword_aliases_T_U_X0():
    t = np.linspace(0, 2, 5)
    resp = forced_response(integrator(), T=t, U=1.0, X0=4.0)
    # y = 4 + t
    np.testing.assert_allclose(resp.outputs, 4 + t, atol=1e-10)


def test_discrete_step():
    t = np.arange(4) * 0.1
    resp = forced_response(discrete(), t, np.ones(4))
    # 0; 0.5*0+1 = 1; 0.5*1+1 = 1.5; 0.5*1.5+1 = 1.75
    np.testing.assert_allclose(resp.outputs, [0, 1, 1.5, 1.75])
    np.testing.assert_allclose(resp.time, t)


@pytest.mark.parametrize("dt, step", [(0.1, 0.1), (True, 1.0)])
def test_discrete_without_timepts(dt, step):
    resp = forced_response(discrete(dt), inputs=np.ones(4))
    # len(inputs) = 4 steps of size dt (1.0 if dt is True)
    np.testing.assert_allclose(resp.time, np.arange(4) * step)
    # same recursion: 0, 1, 1.5, 1.75
    np.testing.assert_allclose(resp.outputs, [0, 1, 1.5, 1.75])


def test_discrete_zero_input():
    resp = forced_response(discrete(1.0), np.arange(4.0), initial_state=8.0)
    # 8, 8/2, 8/4, 8/8
    np.testing.assert_allclose(resp.outputs, [8, 4, 2, 1])


def test_discrete_coarse_timepts_returns_only_given_times():
    t = np.array([0.0, 0.2, 0.4])
    resp = forced_response(discrete(0.1), t, 0, 16.0)
    np.testing.assert_allclose(resp.time, t)
    # system samples: 16, 8, 4, 2, 1; keep every second one
    np.testing.assert_allclose(resp.outputs, [16, 4, 1])


def test_discrete_interpolate():
    resp = forced_response(
        discrete(0.1), np.array([0.0, 0.2, 0.4]), np.array([0.0, 2.0, 4.0]),
        interpolate=True)
    # output at the system sampling rate
    np.testing.assert_allclose(resp.time, [0, 0.1, 0.2, 0.3, 0.4])
    # u = 0,1,2,3,4; x = 0, 0, 0+1, 0.5+2 = 2.5, 1.25+3 = 4.25
    np.testing.assert_allclose(resp.outputs, [0, 0, 1, 2.5, 4.25])


def test_uneven_timepts_rejected():
    with pytest.raises(Exception):
        forced_response(lag(), [0.0, 1.0, 3.0], 1.0)


def test_siso_squeeze_shapes():
    t = np.linspace(0, 1, 5)
    default = forced_response(lag(), t, 1.0)
    kept = forced_response(lag(), t, 1.0, squeeze=False)
    assert default.outputs.shape == (5,)
    assert kept.outputs.shape == (1, 5)
    assert default.states.shape == (1, 5)


def test_mimo_outputs_and_inputs():
    t = np.linspace(0, 2, 5)
    u = np.vstack([np.ones(5), 2 * np.ones(5)])
    resp = forced_response(mimo(), t, u)
    # y1 = t, y2 = 2t
    np.testing.assert_allclose(resp.outputs, np.vstack([t, 2 * t]), atol=1e-10)
    np.testing.assert_allclose(resp.inputs, u)


def test_squeeze_true_single_output_two_inputs():
    sys = ct.ss([[0]], [[1, 1]], [[1]], [[0, 0]])
    t = np.linspace(0, 2, 5)
    resp = forced_response(sys, t, np.ones((2, 5)), squeeze=True)
    assert resp.outputs.shape == (5,)
    # y = integral of (1 + 1) = 2t
    np.testing.assert_allclose(resp.outputs, 2 * t, atol=1e-10)


def test_transpose():
    t = np.linspace(0, 2, 5)
    u = np.column_stack([np.ones(5), 2 * np.ones(5)])  # (time, input)
    resp = forced_response(mimo(), t, u, transpose=True)
    # columns: y1 = t, y2 = 2t
    np.testing.assert_allclose(
        resp.outputs, np.column_stack([t, 2 * t]), atol=1e-10)


def test_tuple_default_has_two_elements():
    t = np.linspace(0, 1, 3)
    result = tuple(forced_response(integrator(), t, 1.0))
    assert len(result) == 2
    np.testing.assert_allclose(result[0], t)
    # y = t
    np.testing.assert_allclose(result[1], t, atol=1e-10)


@pytest.mark.parametrize("keyword", ["return_states", "return_x"])
def test_tuple_with_states(keyword):
    t = np.linspace(0, 1, 3)
    time, y, x = forced_response(integrator(), t, 1.0, **{keyword: True})
    np.testing.assert_allclose(time, t)
    # y = x = t
    np.testing.assert_allclose(y, t, atol=1e-10)
    np.testing.assert_allclose(x, t[np.newaxis, :], atol=1e-10)


def test_list_of_systems():
    t = np.linspace(0, 2, 5)
    resps = forced_response([integrator(), lag()], t, 1.0)
    assert len(resps) == 2
    # integrator: t; lag: 1 - exp(-t)
    np.testing.assert_allclose(resps[0].outputs, t, atol=1e-10)
    np.testing.assert_allclose(resps[1].outputs, 1 - np.exp(-t), atol=1e-10)


def test_nonlinear_system_with_params():
    sys = ct.nlsys(
        lambda t, x, u, params: -params['a'] * x + u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1, params={'a': 1.0})
    t = np.linspace(0, 1, 11)
    resp = forced_response(sys, t, 0, 1.0, params={'a': 2.0})
    # y = exp(-a t) with a = 2; loose tolerance for the numerical ODE solver
    np.testing.assert_allclose(resp.outputs, np.exp(-2 * t), atol=1e-2)


# NOT SETTLED: discrete system, `timepts` spacing coarser than `sys.dt`, nonzero input and interpolate=False: what input applies at the intermediate system steps (held, linearly interpolated, or something else)?
