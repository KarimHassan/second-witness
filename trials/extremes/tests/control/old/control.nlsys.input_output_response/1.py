import warnings

import numpy as np
import pytest

from control.nlsys import input_output_response, nlsys

TIGHT = {"rtol": 1e-10, "atol": 1e-12}
TOL = 1e-7


def lag_system(**kwargs):
    # dx/dt = -a*x + u, y = x, with a = 1 by default
    return nlsys(
        lambda t, x, u, params: -params.get("a", 1.0) * x + u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1, **kwargs)


def integrators():
    # dx/dt = 0, y = x, so the output shows the initial state
    return nlsys(
        lambda t, x, u, params: np.zeros(3),
        lambda t, x, u, params: x,
        inputs=1, outputs=3, states=3)


def static_mimo():
    # y = [u0, u1]
    return nlsys(
        None, lambda t, x, u, params: u, inputs=2, outputs=2)


def discrete_system():
    # x[k+1] = 0.5*x[k] + u[k], y = x
    return nlsys(
        lambda t, x, u, params: 0.5 * x + u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1, dt=1.0)


def test_step_response():
    T = np.linspace(0, 2, 21)
    r = input_output_response(lag_system(), T, 1.0, solve_ivp_kwargs=TIGHT)
    # x(t) = 1 - exp(-t)
    np.testing.assert_allclose(r.time, T)
    np.testing.assert_allclose(np.ravel(r.outputs), 1 - np.exp(-T), atol=TOL)
    np.testing.assert_allclose(r.states, [1 - np.exp(-T)], atol=TOL)


def test_default_input_is_zero():
    T = np.linspace(0, 2, 21)
    r = input_output_response(
        lag_system(), T, initial_state=2.0, squeeze=False,
        solve_ivp_kwargs=TIGHT)
    # u = 0, so x(t) = 2*exp(-t)
    np.testing.assert_allclose(r.outputs, [2 * np.exp(-T)], atol=TOL)
    np.testing.assert_allclose(r.inputs, np.zeros((1, 21)))


def test_default_initial_state_is_zero():
    T = np.linspace(0, 1, 11)
    r = input_output_response(lag_system(), T, solve_ivp_kwargs=TIGHT)
    # x0 = 0 and u = 0, so x stays at 0
    np.testing.assert_allclose(r.states, np.zeros((1, 11)), atol=TOL)


def test_nonlinear_dynamics():
    sys = nlsys(
        lambda t, x, u, params: -x**3,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1)
    T = np.linspace(0, 3, 31)
    r = input_output_response(
        sys, T, initial_state=2.0, solve_ivp_kwargs=TIGHT)
    # x(t) = x0/sqrt(1 + 2*x0^2*t) = 2/sqrt(1 + 8*t)
    np.testing.assert_allclose(
        np.ravel(r.outputs), 2 / np.sqrt(1 + 8 * T), atol=TOL)


def test_output_with_feedthrough():
    sys = nlsys(
        lambda t, x, u, params: -x + u,
        lambda t, x, u, params: x + 3 * u,
        inputs=1, outputs=1, states=1)
    T = np.linspace(0, 1, 11)
    r = input_output_response(sys, T, 2.0, solve_ivp_kwargs=TIGHT)
    # x = 2*(1 - exp(-t)), y = x + 3*2 = 8 - 2*exp(-t)
    np.testing.assert_allclose(
        np.ravel(r.outputs), 8 - 2 * np.exp(-T), atol=TOL)


def test_keyword_aliases():
    T = np.linspace(0, 1, 11)
    t, y, x = input_output_response(
        lag_system(), T=T, U=1.0, X0=3.0, return_x=True, squeeze=False,
        solve_ivp_kwargs=TIGHT)
    # x(t) = 1 + (3 - 1)*exp(-t)
    np.testing.assert_allclose(t, T)
    np.testing.assert_allclose(y, [1 + 2 * np.exp(-T)], atol=TOL)
    np.testing.assert_allclose(x, [1 + 2 * np.exp(-T)], atol=TOL)


def test_tuple_without_states():
    T = np.linspace(0, 1, 11)
    result = input_output_response(lag_system(), T, 1.0)
    assert len(tuple(result)) == 2


def test_tuple_with_return_states():
    T = np.linspace(0, 1, 11)
    result = input_output_response(
        lag_system(), T, 1.0, return_states=True)
    assert len(tuple(result)) == 3


@pytest.mark.parametrize("squeeze, shape", [(True, (11,)), (False, (1, 11))])
def test_squeeze_siso(squeeze, shape):
    T = np.linspace(0, 1, 11)
    r = input_output_response(lag_system(), T, 1.0, squeeze=squeeze)
    assert r.outputs.shape == shape


def test_mimo_outputs_are_2d():
    T = np.linspace(0, 1, 5)
    r = input_output_response(static_mimo(), T, [1, 2])
    assert r.outputs.shape == (2, 5)


def test_input_list_of_numbers_is_broadcast():
    T = np.linspace(0, 1, 5)
    r = input_output_response(static_mimo(), T, [1, 2])
    # each number is repeated over the 5 time points
    expected = [[1, 1, 1, 1, 1], [2, 2, 2, 2, 2]]
    np.testing.assert_allclose(r.inputs, expected)
    np.testing.assert_allclose(r.outputs, expected)


def test_input_list_mixing_array_and_number():
    T = np.linspace(0, 1, 5)
    r = input_output_response(static_mimo(), T, [T**2, 3])
    # T^2 = [0, 1/16, 1/4, 9/16, 1]
    expected = [[0, 0.0625, 0.25, 0.5625, 1], [3, 3, 3, 3, 3]]
    np.testing.assert_allclose(r.inputs, expected)
    np.testing.assert_allclose(r.outputs, expected)


def test_transpose():
    T = np.linspace(0, 1, 5)
    U = np.column_stack([T, 2 * T])
    r = input_output_response(static_mimo(), T, U, transpose=True)
    # static y = u, arrays indexed by (time, signal)
    np.testing.assert_allclose(r.inputs, U)
    np.testing.assert_allclose(r.outputs, U)


def test_initial_state_list_is_flattened_and_stacked():
    T = np.linspace(0, 1, 3)
    r = input_output_response(integrators(), T, initial_state=[[1, 2], 3])
    # [[1, 2], 3] -> [1, 2, 3], constant in time
    np.testing.assert_allclose(
        r.states, [[1, 1, 1], [2, 2, 2], [3, 3, 3]])


@pytest.mark.parametrize("x0, expected", [
    ([1, 2], [1, 2, 0]),    # one zero appended
    ([5], [5, 0, 0]),       # two zeros appended
    (5.0, [5, 0, 0]),       # one element given, two zeros appended
])
def test_initial_state_is_padded_with_zeros(x0, expected):
    T = np.linspace(0, 1, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = input_output_response(integrators(), T, initial_state=x0)
    np.testing.assert_allclose(r.states[:, 0], expected)
    np.testing.assert_allclose(r.states[:, -1], expected)


def test_padding_nonzero_final_state_warns():
    T = np.linspace(0, 1, 3)
    with pytest.warns(Warning):
        input_output_response(integrators(), T, initial_state=[1, 2])


def test_padding_zero_final_state_does_not_warn():
    T = np.linspace(0, 1, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = input_output_response(integrators(), T, initial_state=[1, 0])
    # [1, 0] padded to [1, 0, 0]
    np.testing.assert_allclose(r.states[:, -1], [1, 0, 0])


@pytest.mark.parametrize("name", ["evaluation_times", "t_eval"])
def test_evaluation_times(name):
    T = np.linspace(0, 2, 21)
    t_eval = np.array([0.0, 0.55, 1.25, 2.0])
    r = input_output_response(
        lag_system(), T, 1.0, solve_ivp_kwargs=TIGHT, **{name: t_eval})
    # x(t) = 1 - exp(-t) at the requested times
    np.testing.assert_allclose(r.time, t_eval)
    np.testing.assert_allclose(
        np.ravel(r.outputs), 1 - np.exp(-t_eval), atol=TOL)


def test_params_override_system_defaults():
    T = np.linspace(0, 1, 11)
    r = input_output_response(
        lag_system(params={"a": 1.0}), T, initial_state=1.0,
        params={"a": 2.0}, solve_ivp_kwargs=TIGHT)
    # a = 2, so x(t) = exp(-2*t)
    np.testing.assert_allclose(
        np.ravel(r.outputs), np.exp(-2 * T), atol=TOL)
    assert r.params["a"] == 2.0


@pytest.mark.parametrize("method", ["RK45", "LSODA", "Radau"])
def test_solve_ivp_method(method):
    T = np.linspace(0, 1, 11)
    r = input_output_response(
        lag_system(), T, 1.0, solve_ivp_method=method,
        solve_ivp_kwargs=TIGHT)
    # x(t) = 1 - exp(-t)
    np.testing.assert_allclose(
        np.ravel(r.outputs), 1 - np.exp(-T), atol=1e-6)


def test_signal_names_become_labels():
    sys = nlsys(
        lambda t, x, u, params: -x + u,
        lambda t, x, u, params: x,
        inputs=["force"], outputs=["position"], states=["pos_state"])
    r = input_output_response(sys, np.linspace(0, 1, 5), 1.0)
    assert list(r.input_labels) == ["force"]
    assert list(r.output_labels) == ["position"]
    assert list(r.state_labels) == ["pos_state"]


def test_list_of_systems():
    T = np.linspace(0, 1, 11)
    fast = lag_system(params={"a": 2.0})
    result = input_output_response(
        [lag_system(), fast], T, initial_state=1.0, solve_ivp_kwargs=TIGHT)
    assert type(result).__name__ == "TimeResponseList"
    assert len(result) == 2
    # x(t) = exp(-a*t) with a = 1 and a = 2
    np.testing.assert_allclose(
        np.ravel(result[0].outputs), np.exp(-T), atol=TOL)
    np.testing.assert_allclose(
        np.ravel(result[1].outputs), np.exp(-2 * T), atol=TOL)


def test_discrete_time_response():
    T = np.array([0.0, 1.0, 2.0, 3.0])
    r = input_output_response(discrete_system(), T, np.array([1, 2, 3, 4]))
    # x0 = 0
    # x1 = 0.5*0 + 1 = 1
    # x2 = 0.5*1 + 2 = 2.5
    # x3 = 0.5*2.5 + 3 = 4.25
    np.testing.assert_allclose(r.time, T)
    np.testing.assert_allclose(np.ravel(r.outputs), [0, 1, 2.5, 4.25])


def test_discrete_time_step_mismatch_raises():
    T = np.array([0.0, 0.3, 0.6, 0.9])
    with pytest.raises(ValueError):
        input_output_response(discrete_system(), T, 1.0)


def test_non_io_system_raises_type_error():
    with pytest.raises(TypeError):
        input_output_response("not a system", np.linspace(0, 1, 5))


def blowup_system():
    # dx/dt = x^2 with x0 = 1 gives x = 1/(1 - t), which diverges at t = 1
    return nlsys(
        lambda t, x, u, params: x**2,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1)


def test_integration_failure_raises_runtime_error():
    with pytest.raises(RuntimeError):
        input_output_response(
            blowup_system(), np.linspace(0, 2, 21), initial_state=1.0)


def test_ignore_errors_reports_failure():
    r = input_output_response(
        blowup_system(), np.linspace(0, 2, 21), initial_state=1.0,
        ignore_errors=True)
    assert r.success is False
    assert isinstance(r.message, str) and r.message


def test_successful_run_reports_success():
    r = input_output_response(lag_system(), np.linspace(0, 1, 5), 1.0)
    assert r.success

# LOOKS WRONG: Returns says a SISO output is 1D when "squeeze is not True", I would expect "squeeze is not False", since the squeeze parameter says True gives 1D and False gives 2D.
# LOOKS WRONG: Notes names a `solve_ivp_keywords` parameter, I would expect `solve_ivp_kwargs`, which is the name in the signature and in the Notes' own examples.

# NOT SETTLED: in continuous time the input between samples in `timepts` could be linearly interpolated or held constant; which one does the simulation use?
