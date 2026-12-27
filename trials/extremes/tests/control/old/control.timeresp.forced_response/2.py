import numpy as np
import pytest

import control as ct
from control.timeresp import forced_response


def lag():
    # dx/dt = -x + u, y = x
    return ct.ss([[-1.0]], [[1.0]], [[1.0]], [[0.0]])


def double_integrator():
    # dx1/dt = x2, dx2/dt = u, y = x1
    return ct.ss([[0.0, 1.0], [0.0, 0.0]], [[0.0], [1.0]],
                 [[1.0, 0.0]], [[0.0]])


def two_lags():
    # dx1/dt = -x1 + u1, dx2/dt = -2 x2 + u2, y = x
    return ct.ss([[-1.0, 0.0], [0.0, -2.0]], np.eye(2),
                 np.eye(2), np.zeros((2, 2)))


def discrete(dt=1.0):
    # x[k+1] = 0.5 x[k] + u[k], y[k] = x[k]
    return ct.ss([[0.5]], [[1.0]], [[1.0]], [[0.0]], dt=dt)


T = np.linspace(0.0, 2.0, 5)  # 0, 0.5, 1, 1.5, 2


def test_continuous_step_input():
    resp = forced_response(lag(), T, np.ones(5))
    # y = 1 - exp(-t)
    np.testing.assert_allclose(resp.time, T)
    np.testing.assert_allclose(resp.outputs, 1 - np.exp(-T), atol=1e-10)


def test_scalar_input_is_constant_array():
    resp = forced_response(lag(), T, 3.0)
    # y = 3 (1 - exp(-t))
    np.testing.assert_allclose(resp.outputs, 3 * (1 - np.exp(-T)), atol=1e-10)
    # inputs are 3 at each of the 5 times
    np.testing.assert_allclose(np.ravel(resp.inputs), [3, 3, 3, 3, 3])


def test_ramp_input_is_linearly_interpolated():
    resp = forced_response(lag(), T, T)
    # u = t gives y = t - 1 + exp(-t)
    np.testing.assert_allclose(resp.outputs, T - 1 + np.exp(-T), atol=1e-10)


def test_zero_input_initial_condition():
    resp = forced_response(lag(), T, 0, 2.0)
    # y = 2 exp(-t)
    np.testing.assert_allclose(resp.outputs, 2 * np.exp(-T), atol=1e-10)


def test_default_input_is_zero():
    resp = forced_response(lag(), T, initial_state=4.0)
    # y = 4 exp(-t)
    np.testing.assert_allclose(resp.outputs, 4 * np.exp(-T), atol=1e-10)


def test_forced_plus_initial_response():
    resp = forced_response(lag(), T, 1.0, 3.0)
    # y = 3 exp(-t) + 1 - exp(-t) = 1 + 2 exp(-t)
    np.testing.assert_allclose(resp.outputs, 1 + 2 * np.exp(-T), atol=1e-10)


def test_feedthrough_term():
    sys = ct.ss([[-1.0]], [[1.0]], [[1.0]], [[2.0]])
    resp = forced_response(sys, T, 1.0)
    # y = x + 2u = 1 - exp(-t) + 2 = 3 - exp(-t)
    np.testing.assert_allclose(resp.outputs, 3 - np.exp(-T), atol=1e-10)


def test_double_integrator_states():
    resp = forced_response(double_integrator(), T, 1.0)
    # x1 = t^2 / 2, x2 = t
    np.testing.assert_allclose(resp.states, np.vstack([T**2 / 2, T]),
                               atol=1e-10)
    np.testing.assert_allclose(resp.outputs, T**2 / 2, atol=1e-10)


def test_scalar_initial_state_fills_state_vector():
    resp = forced_response(double_integrator(), T, 0, 1.0)
    # x0 = [1, 1]: x1 = 1 + t, x2 = 1
    np.testing.assert_allclose(resp.states, np.vstack([1 + T, np.ones(5)]),
                               atol=1e-10)


def test_vector_initial_state():
    resp = forced_response(double_integrator(), T, 0, [2.0, -1.0])
    # x1 = 2 - t, x2 = -1
    np.testing.assert_allclose(resp.states, np.vstack([2 - T, -np.ones(5)]),
                               atol=1e-10)


def test_matlab_style_keywords():
    resp = forced_response(lag(), T=T, U=np.ones(5), X0=3.0)
    # y = 1 + (3 - 1) exp(-t)
    np.testing.assert_allclose(resp.outputs, 1 + 2 * np.exp(-T), atol=1e-10)


def test_mimo_response():
    U = np.vstack([np.ones(5), 2 * np.ones(5)])
    resp = forced_response(two_lags(), T, U)
    # y1 = 1 - exp(-t); y2 = (2/2)(1 - exp(-2t))
    expected = np.vstack([1 - np.exp(-T), 1 - np.exp(-2 * T)])
    assert resp.outputs.shape == (2, 5)
    assert resp.states.shape == (2, 5)
    np.testing.assert_allclose(resp.outputs, expected, atol=1e-10)
    np.testing.assert_allclose(resp.inputs, U)


def test_transpose():
    U = np.column_stack([np.ones(5), 2 * np.ones(5)])  # (time, input)
    resp = forced_response(two_lags(), T, U, transpose=True)
    # same values as y1 = 1 - exp(-t), y2 = 1 - exp(-2t), indexed (time, out)
    expected = np.column_stack([1 - np.exp(-T), 1 - np.exp(-2 * T)])
    np.testing.assert_allclose(resp.outputs, expected, atol=1e-10)
    np.testing.assert_allclose(resp.states, expected, atol=1e-10)
    np.testing.assert_allclose(resp.inputs, U)


def test_siso_output_is_1d_and_states_2d():
    resp = forced_response(lag(), T, 1.0)
    assert resp.outputs.shape == (5,)
    assert resp.states.shape == (1, 5)


def test_squeeze_false_keeps_2d():
    resp = forced_response(lag(), T, 1.0, squeeze=False)
    assert resp.outputs.shape == (1, 5)


def test_squeeze_true_removes_singleton_output():
    sys = ct.ss([[-1.0]], [[1.0, 1.0]], [[1.0]], [[0.0, 0.0]])
    U = np.ones((2, 5))
    kept = forced_response(sys, T, U)
    squeezed = forced_response(sys, T, U, squeeze=True)
    # not SISO, so default is (outputs, time) = (1, 5)
    assert kept.outputs.shape == (1, 5)
    assert squeezed.outputs.shape == (5,)
    # u1 + u2 = 2, so y = 2 (1 - exp(-t))
    np.testing.assert_allclose(squeezed.outputs, 2 * (1 - np.exp(-T)),
                               atol=1e-10)


def test_tuple_assignment_default_has_two_items():
    result = forced_response(lag(), T, 1.0)
    t, y = result
    np.testing.assert_allclose(t, T)
    # y = 1 - exp(-t)
    np.testing.assert_allclose(y, 1 - np.exp(-T), atol=1e-10)


@pytest.mark.parametrize("keyword", ["return_states", "return_x"])
def test_tuple_assignment_with_states(keyword):
    t, y, x = forced_response(lag(), T, 1.0, **{keyword: True})
    # x = y = 1 - exp(-t)
    np.testing.assert_allclose(t, T)
    np.testing.assert_allclose(y, 1 - np.exp(-T), atol=1e-10)
    np.testing.assert_allclose(x, [1 - np.exp(-T)], atol=1e-10)


def test_list_of_systems():
    fast = ct.ss([[-2.0]], [[2.0]], [[1.0]], [[0.0]])
    resp = forced_response([lag(), fast], T, 1.0)
    assert len(resp) == 2
    # y = 1 - exp(-t) and y = 1 - exp(-2t)
    np.testing.assert_allclose(resp[0].outputs, 1 - np.exp(-T), atol=1e-10)
    np.testing.assert_allclose(resp[1].outputs, 1 - np.exp(-2 * T),
                               atol=1e-10)


def test_discrete_with_timepts():
    resp = forced_response(discrete(), np.arange(5.0), np.ones(5))
    # 0; 0+1 = 1; 0.5+1 = 1.5; 0.75+1 = 1.75; 0.875+1 = 1.875
    np.testing.assert_allclose(resp.outputs, [0, 1, 1.5, 1.75, 1.875])
    np.testing.assert_allclose(resp.time, [0, 1, 2, 3, 4])


def test_discrete_zero_input_initial_condition():
    resp = forced_response(discrete(), np.arange(4.0), 0, 8.0)
    # 8, 8/2 = 4, 4/2 = 2, 2/2 = 1
    np.testing.assert_allclose(resp.outputs, [8, 4, 2, 1])


@pytest.mark.parametrize("dt, step", [(0.5, 0.5), (True, 1.0), (None, 1.0)])
def test_discrete_without_timepts(dt, step):
    resp = forced_response(discrete(dt), inputs=np.ones(4))
    # 4 samples spaced by dt (1.0 if undetermined)
    np.testing.assert_allclose(resp.time, step * np.arange(4))
    # 0, 1, 1.5, 1.75
    np.testing.assert_allclose(resp.outputs, [0, 1, 1.5, 1.75])


def test_discrete_interpolate_true():
    resp = forced_response(discrete(0.5), [0.0, 1.0, 2.0], [0.0, 2.0, 4.0],
                           interpolate=True)
    # u at system rate: 0, 1, 2, 3, 4
    # y: 0; 0+0 = 0; 0+1 = 1; 0.5+2 = 2.5; 1.25+3 = 4.25
    np.testing.assert_allclose(resp.time, [0, 0.5, 1, 1.5, 2])
    np.testing.assert_allclose(resp.outputs, [0, 0, 1, 2.5, 4.25])


def test_discrete_interpolate_false_returns_given_times():
    resp = forced_response(discrete(0.5), [0.0, 1.0, 2.0], [0.0, 2.0, 4.0],
                           interpolate=False)
    np.testing.assert_allclose(resp.time, [0, 1, 2])
    # system-rate y = 0, 0, 1, 2.5, 4.25; keep samples at t = 0, 1, 2
    np.testing.assert_allclose(resp.outputs, [0, 1, 4.25])


def test_interpolate_has_no_effect_on_continuous():
    resp = forced_response(lag(), T, T, interpolate=True)
    np.testing.assert_allclose(resp.time, T)
    # y = t - 1 + exp(-t)
    np.testing.assert_allclose(resp.outputs, T - 1 + np.exp(-T), atol=1e-10)


def test_nonlinear_system_with_params():
    sys = ct.nlsys(
        lambda t, x, u, params: -params.get("a", 1.0) * x + u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1)
    t = np.linspace(0.0, 2.0, 21)
    resp = forced_response(sys, t, np.ones(21), params={"a": 2.0})
    # y = (1 - exp(-2t)) / 2; numerical integration, so loose tolerance
    np.testing.assert_allclose(resp.outputs, (1 - np.exp(-2 * t)) / 2,
                               atol=1e-2)


def test_unevenly_spaced_times_rejected():
    with pytest.raises(Exception):
        forced_response(lag(), [0.0, 1.0, 3.0], [1.0, 1.0, 1.0])


def test_discrete_zero_input_requires_timepts():
    with pytest.raises(Exception):
        forced_response(discrete(), inputs=0)


# LOOKS WRONG: with timepts None, "len(inputs)" time steps are simulated; I would expect the length of the time axis (inputs.shape[-1], or shape[0] if transpose), since len() of a 2D (input, time) array is the number of inputs.

# NOT SETTLED: resp.inputs is described as indexed by input and time, but squeezing is described only for outputs; for a SISO system, should resp.inputs be 1D or 2D?
