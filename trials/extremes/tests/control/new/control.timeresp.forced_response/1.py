import numpy as np
import pytest

import control as ct
from control.timeresp import forced_response


def close(got, expected, rtol=1e-6):
    got = np.asarray(got)
    expected = np.asarray(expected)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


def lag():
    # dx/dt = -x + u, y = x
    return ct.ss([[-1.0]], [[1.0]], [[1.0]], [[0.0]])


def discrete_lag(dt=1.0):
    # x[k+1] = 0.5 x[k] + u[k], y = x
    return ct.ss([[0.5]], [[1.0]], [[1.0]], [[0.0]], dt)


def two_lags():
    return ct.ss(np.diag([-1.0, -2.0]), np.eye(2), np.eye(2), np.zeros((2, 2)))


def test_continuous_constant_scalar_input():
    t = np.linspace(0, 5, 11)
    resp = forced_response(lag(), t, 1.0)
    close(resp.time, t)
    # y = 1 - exp(-t)
    close(resp.outputs, 1 - np.exp(-t))
    # scalar input becomes a constant array of ones
    close(np.ravel(resp.inputs), np.ones(11))


def test_continuous_ramp_is_linearly_interpolated_exactly():
    t = np.linspace(0, 4, 9)
    resp = forced_response(lag(), t, t)
    # u = t gives y = t - 1 + exp(-t)
    close(resp.outputs, t - 1 + np.exp(-t))


def test_continuous_initial_condition_only():
    t = np.linspace(0, 3, 7)
    resp = forced_response(lag(), t, initial_state=2.0)
    # y = 2 exp(-t)
    close(resp.outputs, 2 * np.exp(-t))


def test_initial_condition_and_input_superpose():
    t = np.linspace(0, 3, 7)
    resp = forced_response(lag(), t, 1.0, 3.0)
    # y = 3 exp(-t) + (1 - exp(-t)) = 1 + 2 exp(-t)
    close(resp.outputs, 1 + 2 * np.exp(-t))


def test_direct_feedthrough():
    sys = ct.ss([[-1.0]], [[1.0]], [[1.0]], [[2.0]])
    t = np.linspace(0, 3, 7)
    resp = forced_response(sys, t, 1.0)
    # y = x + 2u = (1 - exp(-t)) + 2 = 3 - exp(-t)
    close(resp.outputs, 3 - np.exp(-t))


def test_double_integrator_states():
    sys = ct.ss([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0]])
    t = np.linspace(0, 4, 5)
    resp = forced_response(sys, t, 1.0)
    # position = t^2 / 2, velocity = t
    close(resp.outputs, t**2 / 2)
    close(resp.states, np.vstack([t**2 / 2, t]))


def test_scalar_initial_state_fills_all_states():
    t = np.linspace(0, 2, 5)
    resp = forced_response(two_lags(), t, initial_state=3.0)
    # x0 = [3, 3]; y1 = 3 exp(-t), y2 = 3 exp(-2t)
    close(resp.outputs, np.vstack([3 * np.exp(-t), 3 * np.exp(-2 * t)]))


def test_mimo_outputs_are_indexed_by_output_and_time():
    t = np.linspace(0, 2, 5)
    u = np.vstack([np.ones(5), 2 * np.ones(5)])
    resp = forced_response(two_lags(), t, u)
    # y1 = 1 - exp(-t); y2 = (2/2)(1 - exp(-2t))
    expected = np.vstack([1 - np.exp(-t), 1 - np.exp(-2 * t)])
    close(resp.outputs, expected)
    close(resp.states, expected)
    close(resp.inputs, u)


def test_transfer_function_input():
    t = np.linspace(0, 3, 7)
    resp = forced_response(ct.tf([1], [1, 1]), t, 1.0)
    # 1/(s+1) step response = 1 - exp(-t)
    close(resp.outputs, 1 - np.exp(-t))


def test_transpose():
    t = np.linspace(0, 2, 5)
    u = np.column_stack([np.ones(5), 2 * np.ones(5)])
    resp = forced_response(two_lags(), t, u, transpose=True)
    # same values as the MIMO case, indexed (time, signal)
    expected = np.column_stack([1 - np.exp(-t), 1 - np.exp(-2 * t)])
    close(resp.time, t)
    close(resp.outputs, expected)
    close(resp.states, expected)


def test_squeeze_false_keeps_siso_output_2d():
    t = np.linspace(0, 2, 5)
    resp = forced_response(lag(), t, 1.0, squeeze=False)
    # y = 1 - exp(-t), shape (1, 5)
    close(resp.outputs, (1 - np.exp(-t))[np.newaxis, :])


def test_squeeze_true_removes_single_output_dimension():
    sys = ct.ss([[-1.0]], [[1.0, 1.0]], [[1.0]], [[0.0, 0.0]])
    t = np.linspace(0, 2, 5)
    resp = forced_response(sys, t, np.ones((2, 5)), squeeze=True)
    # two unit inputs add: y = 2 (1 - exp(-t))
    close(resp.outputs, 2 * (1 - np.exp(-t)))


def test_tuple_default_returns_time_and_output():
    t = np.linspace(0, 2, 5)
    result = tuple(forced_response(lag(), t, 1.0))
    assert len(result) == 2
    close(result[0], t)
    # y = 1 - exp(-t)
    close(result[1], 1 - np.exp(-t))


@pytest.mark.parametrize("keyword", ["return_states", "return_x"])
def test_tuple_with_states(keyword):
    t = np.linspace(0, 2, 5)
    tout, yout, xout = forced_response(lag(), t, 1.0, **{keyword: True})
    close(tout, t)
    # x = y = 1 - exp(-t)
    close(yout, 1 - np.exp(-t))
    close(xout, (1 - np.exp(-t))[np.newaxis, :])


def test_list_of_systems():
    t = np.linspace(0, 2, 5)
    other = ct.ss([[-2.0]], [[2.0]], [[1.0]], [[0.0]])
    resps = forced_response([lag(), other], t, 1.0)
    assert len(resps) == 2
    # 1 - exp(-t) and 1 - exp(-2t)
    close(resps[0].outputs, 1 - np.exp(-t))
    close(resps[1].outputs, 1 - np.exp(-2 * t))


def test_discrete_step():
    t = np.arange(5.0)
    resp = forced_response(discrete_lag(), t, 1.0)
    # 0, 0+1, 0.5+1, 0.75+1, 0.875+1
    close(resp.time, t)
    close(resp.outputs, [0, 1, 1.5, 1.75, 1.875])


def test_discrete_zero_input_initial_condition():
    resp = forced_response(discrete_lag(), np.arange(4.0), 0, 8.0)
    # 8, 8/2, 4/2, 2/2
    close(resp.outputs, [8, 4, 2, 1])


@pytest.mark.parametrize("dt, step", [(0.1, 0.1), (True, 1.0)])
def test_discrete_without_timepts(dt, step):
    resp = forced_response(discrete_lag(dt), inputs=np.ones(4))
    # len(inputs) = 4 samples spaced by dt (1.0 if dt is True)
    close(resp.time, [0, step, 2 * step, 3 * step])
    # 0, 1, 0.5+1, 0.75+1
    close(resp.outputs, [0, 1, 1.5, 1.75])


def test_discrete_interpolate_true():
    resp = forced_response(
        discrete_lag(0.5), [0.0, 1.0, 2.0], [0.0, 2.0, 4.0],
        interpolate=True)
    close(resp.time, [0, 0.5, 1, 1.5, 2])
    # u = 0,1,2,3,4; x = 0, 0, 0+1, 0.5+2, 1.25+3
    close(resp.outputs, [0, 0, 1, 2.5, 4.25])


def test_discrete_interpolate_false_returns_only_given_times():
    resp = forced_response(discrete_lag(0.5), [0.0, 1.0, 2.0], 1.0)
    close(resp.time, [0, 1, 2])
    # at sample rate: 0, 1, 1.5, 1.75, 1.875; keep every second one
    close(resp.outputs, [0, 1.5, 1.875])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_continuous_input_magnitude(scale):
    t = np.linspace(0, 5, 11)
    resp = forced_response(lag(), t, scale)
    # y = scale (1 - exp(-t))
    close(resp.outputs, scale * (1 - np.exp(-t)))


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_continuous_initial_state_magnitude(scale):
    t = np.linspace(0, 5, 11)
    resp = forced_response(lag(), t, initial_state=scale)
    # y = scale exp(-t)
    close(resp.outputs, scale * np.exp(-t))


@pytest.mark.parametrize("tau", [1e-12, 1e12])
def test_continuous_time_units(tau):
    sys = ct.ss([[-1 / tau]], [[1 / tau]], [[1.0]], [[0.0]])
    k = np.arange(6.0)
    resp = forced_response(sys, k * tau, 1.0)
    close(resp.time, k * tau)
    # y(k tau) = 1 - exp(-k)
    close(resp.outputs, 1 - np.exp(-k))


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_discrete_input_magnitude(scale):
    resp = forced_response(discrete_lag(), np.arange(4.0), scale)
    # scale * (0, 1, 1.5, 1.75)
    close(resp.outputs, scale * np.array([0, 1, 1.5, 1.75]))


def test_second_call_with_new_input_and_initial_state():
    sys = lag()
    t = np.linspace(0, 3, 7)
    first = forced_response(sys, t, 1.0)
    second = forced_response(sys, t, 2.0)
    third = forced_response(sys, t, 2.0, 5.0)
    # 1 - exp(-t)
    close(first.outputs, 1 - np.exp(-t))
    # 2 (1 - exp(-t))
    close(second.outputs, 2 * (1 - np.exp(-t)))
    # 5 exp(-t) + 2 (1 - exp(-t)) = 2 + 3 exp(-t)
    close(third.outputs, 2 + 3 * np.exp(-t))


def test_second_call_with_new_time_step():
    sys = lag()
    for t in (np.linspace(0, 1, 6), np.linspace(0, 4, 6)):
        resp = forced_response(sys, t, 1.0)
        # y = 1 - exp(-t)
        close(resp.outputs, 1 - np.exp(-t))


def test_nonlinear_system_and_changed_params():
    def update(t, x, u, params):
        return -params.get("a", 1.0) * x + u

    def output(t, x, u, params):
        return x

    sys = ct.nlsys(update, output, inputs=1, outputs=1, states=1)
    t = np.linspace(0, 2, 11)
    for a in (1.0, 2.0):
        resp = forced_response(sys, t, 1.0, params={"a": a})
        # y = (1 - exp(-a t)) / a; looser tolerance for the ODE solver
        close(resp.outputs, (1 - np.exp(-a * t)) / a, rtol=1e-2)


# LOOKS WRONG: with timepts None, "len(inputs)" time steps are simulated; expected the length of the time axis (inputs.shape[-1], or shape[0] if transposed), since len of a 2D (inputs, time) array is the number of inputs.
# NOT SETTLED: for a discrete system with timepts coarser than dt and interpolate=False, is the input at the intermediate samples linearly interpolated or held?
