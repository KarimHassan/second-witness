import warnings

import numpy as np
import pytest

from control.nlsys import NonlinearIOSystem, input_output_response

TIGHT = {'rtol': 1e-10, 'atol': 1e-14}


def integrator():
    # xdot = u, y = x
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([u[0]]),
        lambda t, x, u, params: np.array([x[0]]),
        inputs=1, outputs=1, states=1)


def decay(a=1.0):
    # xdot = -a x, y = x
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([-params['a'] * x[0]]),
        lambda t, x, u, params: np.array([x[0]]),
        inputs=1, outputs=1, states=1, params={'a': a})


def static_gain(k):
    # y = k u, no states
    return NonlinearIOSystem(
        None, lambda t, x, u, params: np.array([k * u[0]]),
        inputs=1, outputs=1)


def static_passthrough(m):
    # y = u with m channels
    return NonlinearIOSystem(
        None, lambda t, x, u, params: np.array(u),
        inputs=m, outputs=m)


def hold(n):
    # xdot = 0, y = x
    return NonlinearIOSystem(
        lambda t, x, u, params: np.zeros(n),
        lambda t, x, u, params: np.array(x),
        inputs=1, outputs=n, states=n)


def discrete():
    # x[k+1] = 0.5 x[k] + u[k], y = 2 x
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([0.5 * x[0] + u[0]]),
        lambda t, x, u, params: np.array([2 * x[0]]),
        inputs=1, outputs=1, states=1, dt=1.0)


def close(got, expected, rtol=1e-6):
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


def test_integrator_constant_input():
    T = np.linspace(0, 4, 5)
    resp = input_output_response(integrator(), T, 2.0, 1.0,
                                 solve_ivp_kwargs=TIGHT)
    # x = 1 + 2 t
    close(resp.time, [0, 1, 2, 3, 4])
    close(resp.outputs, [1, 3, 5, 7, 9])
    assert resp.states.shape == (1, 5)
    close(resp.states, [[1, 3, 5, 7, 9]])
    close(np.ravel(resp.inputs), [2, 2, 2, 2, 2])


def test_exponential_decay():
    T = np.linspace(0, 2, 5)
    resp = input_output_response(decay(1.0), T, 0, 3.0,
                                 solve_ivp_kwargs=TIGHT)
    # y = 3 exp(-t), t = 0, 0.5, 1, 1.5, 2
    close(resp.outputs, 3 * np.exp(-np.array([0, 0.5, 1, 1.5, 2])))


def test_keyword_aliases_and_return_x():
    T = np.linspace(0, 2, 3)
    t, y, x = input_output_response(
        integrator(), T=T, U=3.0, X0=1.0, return_x=True,
        solve_ivp_kwargs=TIGHT)
    # x = 1 + 3 t
    close(t, [0, 1, 2])
    close(y, [1, 4, 7])
    close(x, [[1, 4, 7]])


def test_tuple_without_states_has_two_elements():
    result = input_output_response(static_gain(2.0), [0, 1, 2], 4.0)
    t, y = result
    # y = 2 * 4
    close(y, [8, 8, 8])


def test_return_states_keyword():
    t, y, x = input_output_response(
        discrete(), np.arange(3.0), 1.0, 8.0, return_states=True)
    # x: 8, 0.5*8+1 = 5, 0.5*5+1 = 3.5
    close(x, [[8, 5, 3.5]])
    close(y, [16, 10, 7])


@pytest.mark.parametrize('name', ['evaluation_times', 't_eval'])
def test_evaluation_times(name):
    resp = input_output_response(
        integrator(), np.linspace(0, 4, 5), 2.0, 1.0,
        solve_ivp_kwargs=TIGHT, **{name: [0, 0.5, 2.5, 4]})
    # 1 + 2 t
    close(resp.time, [0, 0.5, 2.5, 4])
    close(resp.outputs, [1, 2, 6, 9])


def test_squeeze_settings_siso():
    T = [0, 1, 2]
    sys = static_gain(1.0)
    assert input_output_response(sys, T, 1.0).outputs.shape == (3,)
    assert input_output_response(
        sys, T, 1.0, squeeze=True).outputs.shape == (3,)
    assert input_output_response(
        sys, T, 1.0, squeeze=False).outputs.shape == (1, 3)


def test_list_inputs_are_stacked_and_broadcast():
    T = np.arange(5.0)
    ramp = np.array([0.0, 1, 2, 3, 4])
    resp = input_output_response(
        static_passthrough(4), T, [np.array([1.0, 2.0]), 3.0, ramp])
    expected = [[1] * 5, [2] * 5, [3] * 5, [0, 1, 2, 3, 4]]
    close(resp.outputs, expected)
    close(resp.inputs, expected)


def test_transpose():
    T = np.arange(3.0)
    U = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    resp = input_output_response(
        static_passthrough(2), T, U, transpose=True)
    assert resp.outputs.shape == (3, 2)
    close(resp.outputs, U)
    close(resp.inputs, U)


def test_initial_state_list_padded_with_trailing_zero_no_warning():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        resp = input_output_response(
            hold(4), [0, 1], 0, [np.array([1.0, 2.0]), 0])
    assert not [w for w in record if issubclass(w.category, UserWarning)]
    # [1, 2, 0] padded to [1, 2, 0, 0]
    np.testing.assert_allclose(
        resp.states, [[1, 1], [2, 2], [0, 0], [0, 0]], rtol=1e-6)


def test_initial_state_padding_nonzero_warns():
    with pytest.warns(UserWarning):
        resp = input_output_response(hold(3), [0, 1], 0, [1.0, 2.0])
    # [1, 2] padded to [1, 2, 0]
    np.testing.assert_allclose(
        resp.states, [[1, 1], [2, 2], [0, 0]], rtol=1e-6)


def test_discrete_time():
    resp = input_output_response(discrete(), np.arange(5.0), 1.0, 8.0)
    # x: 8, 5, 3.5, 2.75, 2.375; y = 2 x
    close(resp.outputs, [16, 10, 7, 5.5, 4.75])
    close(resp.states, [[8, 5, 3.5, 2.75, 2.375]])


def test_discrete_time_step_mismatch():
    with pytest.raises(ValueError):
        input_output_response(discrete(), [0, 0.3, 0.6], 1.0)


def test_not_an_io_system():
    with pytest.raises(TypeError):
        input_output_response(3.0, [0, 1, 2])


def test_list_of_systems():
    resp = input_output_response(
        [static_gain(2.0), static_gain(5.0)], [0, 1, 2], 3.0)
    assert len(resp) == 2
    # 2*3 = 6, 5*3 = 15
    close(resp[0].outputs, [6, 6, 6])
    close(resp[1].outputs, [15, 15, 15])


def test_params_override_then_default_on_second_call():
    sys = decay(1.0)
    T = np.linspace(0, 1, 3)
    first = input_output_response(
        sys, T, 0, 1.0, params={'a': 3.0}, solve_ivp_kwargs=TIGHT)
    second = input_output_response(
        sys, T, 0, 1.0, solve_ivp_kwargs=TIGHT)
    # exp(-3 t) and then exp(-t)
    close(first.outputs, np.exp([0, -1.5, -3]))
    close(second.outputs, np.exp([0, -0.5, -1]))
    assert first.params['a'] == 3.0


def test_second_call_with_new_initial_state_and_input():
    sys = integrator()
    T = [0, 1, 2]
    input_output_response(sys, T, 1.0, 1.0, solve_ivp_kwargs=TIGHT)
    resp = input_output_response(sys, T, 4.0, -2.0, solve_ivp_kwargs=TIGHT)
    # -2 + 4 t
    np.testing.assert_allclose(resp.outputs, [-2, 2, 6], rtol=1e-6)


@pytest.mark.parametrize('scale', [1e-12, 1e12])
def test_static_scaled_values(scale):
    resp = input_output_response(static_gain(3.0), [0, 1, 2], 2 * scale)
    # 3 * 2 * scale = 6 scale
    close(resp.outputs, np.full(3, 6 * scale))


@pytest.mark.parametrize('scale', [1e-12, 1e12])
def test_integrator_scaled_values(scale):
    resp = input_output_response(
        integrator(), np.arange(4.0), 3 * scale, 2 * scale,
        solve_ivp_kwargs={'rtol': 1e-10, 'atol': 1e-14 * scale})
    # (2 + 3 t) * scale
    close(resp.outputs, np.array([2, 5, 8, 11]) * scale)


@pytest.mark.parametrize('scale', [1e-12, 1e12])
def test_discrete_scaled_values(scale):
    resp = input_output_response(discrete(), np.arange(3.0), scale, 8 * scale)
    # y = 2 * [8, 5, 3.5] * scale
    close(resp.outputs, np.array([16, 10, 7]) * scale)


@pytest.mark.parametrize('tau', [1e-12, 1e12])
def test_scaled_time(tau):
    T = np.linspace(0, 2 * tau, 5)
    resp = input_output_response(
        decay(1 / tau), T, 0, 1.0, solve_ivp_kwargs=TIGHT)
    # exp(-t/tau), t/tau = 0, 0.5, 1, 1.5, 2
    close(resp.time, np.array([0, 0.5, 1, 1.5, 2]) * tau)
    close(resp.outputs, np.exp([0, -0.5, -1, -1.5, -2]))


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_solver_failure_raises_or_is_reported():
    # xdot = x^2, x(0) = 1 escapes to infinity at t = 1
    sys = NonlinearIOSystem(
        lambda t, x, u, params: np.array([x[0] ** 2]),
        lambda t, x, u, params: np.array([x[0]]),
        inputs=1, outputs=1, states=1)
    T = np.linspace(0, 2, 5)
    with pytest.raises(RuntimeError):
        input_output_response(sys, T, 0, 1.0)
    resp = input_output_response(sys, T, 0, 1.0, ignore_errors=True)
    assert resp.success is False
    assert resp.message


# LOOKS WRONG: response.outputs is said to be 1D if SISO and "squeeze is not True"; I would expect "squeeze is not False", since the next sentence and the squeeze parameter say False gives a 2D array.
# LOOKS WRONG: the Notes name a `solve_ivp_keywords` parameter; I would expect `solve_ivp_kwargs`, which is the name in the signature and parameter list.
# NOT SETTLED: how is a continuous-time input defined between the points in timepts (linear interpolation, zero-order hold, or something else)?
# NOT SETTLED: is a nonzero scalar initial_state for a multi-state system applied to every state, or only to the first with the rest padded with zeros?
