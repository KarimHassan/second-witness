import warnings

import numpy as np
import pytest

from control.nlsys import NonlinearIOSystem, input_output_response

TIGHT = {'rtol': 1e-10, 'atol': 1e-12}


def scalar_discrete(dt=True, **kwargs):
    # x[k+1] = 0.5 x[k] + u[k],  y[k] = x[k]
    return NonlinearIOSystem(
        lambda t, x, u, params: 0.5 * x + u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1, dt=dt, **kwargs)


def two_channel_discrete():
    # x[k+1] = u[k],  y[k] = x[k]
    return NonlinearIOSystem(
        lambda t, x, u, params: np.array([u[0], u[1]]),
        lambda t, x, u, params: x,
        inputs=2, outputs=2, states=2, dt=True)


def holding_system(nstates):
    # x[k+1] = x[k], y[k] = x[k], so the initial state stays visible
    return NonlinearIOSystem(
        lambda t, x, u, params: x,
        lambda t, x, u, params: x,
        inputs=1, outputs=nstates, states=nstates, dt=True)


def integrator():
    # dx/dt = u,  y = x
    return NonlinearIOSystem(
        lambda t, x, u, params: u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1)


def decay():
    # dx/dt = -x + u,  y = 3 x
    return NonlinearIOSystem(
        lambda t, x, u, params: -x + u,
        lambda t, x, u, params: 3 * x,
        inputs=1, outputs=1, states=1)


def test_discrete_recursion():
    T = np.arange(4)
    res = input_output_response(scalar_discrete(), T, [1, 2, 3, 4], 2.0)
    # x0 = 2; x1 = 0.5*2 + 1 = 2; x2 = 0.5*2 + 2 = 3; x3 = 0.5*3 + 3 = 4.5
    np.testing.assert_allclose(res.time, [0, 1, 2, 3])
    np.testing.assert_allclose(res.outputs, [2, 2, 3, 4.5])
    np.testing.assert_allclose(res.states, [[2, 2, 3, 4.5]])
    np.testing.assert_allclose(np.squeeze(res.inputs), [1, 2, 3, 4])


def test_default_input_and_initial_state_are_zero():
    res = input_output_response(scalar_discrete(), np.arange(4))
    # x0 = 0 and u = 0, so every x = 0.5*0 + 0 = 0
    np.testing.assert_allclose(res.outputs, np.zeros(4))
    np.testing.assert_allclose(res.states, np.zeros((1, 4)))


def test_scalar_input_is_held_over_all_times():
    res = input_output_response(scalar_discrete(), np.arange(4), 1.0)
    # 0; 0.5*0+1 = 1; 0.5*1+1 = 1.5; 0.5*1.5+1 = 1.75
    np.testing.assert_allclose(res.outputs, [0, 1, 1.5, 1.75])


def test_continuous_step_response_matches_analytic_solution():
    T = np.linspace(0, 2, 21)
    res = input_output_response(
        decay(), T, 2.0, 5.0, solve_ivp_kwargs=TIGHT)
    # x(t) = u + (x0 - u) exp(-t) = 2 + 3 exp(-t); y = 3 x
    x = 2 + 3 * np.exp(-T)
    np.testing.assert_allclose(res.time, T)
    np.testing.assert_allclose(res.states, x[np.newaxis, :], rtol=1e-7)
    np.testing.assert_allclose(res.outputs, 3 * x, rtol=1e-7)


def test_solve_ivp_method_is_accepted():
    T = np.linspace(0, 1, 11)
    res = input_output_response(
        decay(), T, 0.0, 1.0, solve_ivp_method='LSODA',
        solve_ivp_kwargs=TIGHT)
    # y = 3 exp(-t)
    np.testing.assert_allclose(res.outputs, 3 * np.exp(-T), rtol=1e-6)


def test_evaluation_times():
    res = input_output_response(
        integrator(), np.linspace(0, 2, 5), 2.0, 1.0,
        evaluation_times=[0, 0.25, 2.0], solve_ivp_kwargs=TIGHT)
    # y = 1 + 2 t: 1, 1 + 0.5 = 1.5, 1 + 4 = 5
    np.testing.assert_allclose(res.time, [0, 0.25, 2.0])
    np.testing.assert_allclose(res.outputs, [1, 1.5, 5], rtol=1e-7)


def test_keyword_aliases():
    res = input_output_response(
        integrator(), T=np.linspace(0, 2, 5), U=2.0, X0=1.0,
        t_eval=[0, 1, 2], solve_ivp_kwargs=TIGHT)
    # y = 1 + 2 t: 1, 3, 5
    np.testing.assert_allclose(res.time, [0, 1, 2])
    np.testing.assert_allclose(res.outputs, [1, 3, 5], rtol=1e-7)


def test_tuple_unpacking_returns_time_and_outputs():
    result = input_output_response(scalar_discrete(), np.arange(3), 1.0)
    t, y = result
    # 0; 1; 0.5*1 + 1 = 1.5
    np.testing.assert_allclose(t, [0, 1, 2])
    np.testing.assert_allclose(y, [0, 1, 1.5])


@pytest.mark.parametrize("keyword", ["return_states", "return_x"])
def test_tuple_unpacking_with_states(keyword):
    t, y, x = input_output_response(
        scalar_discrete(), np.arange(3), 1.0, **{keyword: True})
    # 0; 1; 0.5*1 + 1 = 1.5
    np.testing.assert_allclose(t, [0, 1, 2])
    np.testing.assert_allclose(y, [0, 1, 1.5])
    np.testing.assert_allclose(x, [[0, 1, 1.5]])


def test_squeeze_false_gives_2d_siso_output():
    res = input_output_response(
        scalar_discrete(), np.arange(3), 1.0, squeeze=False)
    assert res.outputs.shape == (1, 3)
    # 0; 1; 1.5
    np.testing.assert_allclose(res.outputs, [[0, 1, 1.5]])


def test_squeeze_true_gives_1d_single_output():
    res = input_output_response(
        scalar_discrete(), np.arange(3), 1.0, squeeze=True)
    assert res.outputs.shape == (3,)
    # 0; 1; 1.5
    np.testing.assert_allclose(res.outputs, [0, 1, 1.5])


def test_list_inputs_are_broadcast_and_stacked():
    res = input_output_response(
        two_channel_discrete(), np.arange(4), [np.array([1, 2, 3, 4]), 7.0])
    # outputs are the inputs delayed by one step, starting from zero
    np.testing.assert_allclose(res.inputs, [[1, 2, 3, 4], [7, 7, 7, 7]])
    np.testing.assert_allclose(res.outputs, [[0, 1, 2, 3], [0, 7, 7, 7]])
    assert res.states.shape == (2, 4)


def test_transpose():
    U = np.array([[1, 5], [2, 6], [3, 7], [4, 8]])  # (time, input)
    res = input_output_response(
        two_channel_discrete(), np.arange(4), U, transpose=True)
    # one step delay of each column, starting from zero
    expected = np.array([[0, 0], [1, 5], [2, 6], [3, 7]])
    np.testing.assert_allclose(res.outputs, expected)
    np.testing.assert_allclose(res.states, expected)
    np.testing.assert_allclose(res.inputs, U)


def test_initial_state_list_is_flattened_and_stacked():
    res = input_output_response(
        holding_system(3), np.arange(2), 0, [np.array([1, 2]), 3])
    # stacked state = [1, 2, 3], held at both times
    np.testing.assert_allclose(res.states, [[1, 1], [2, 2], [3, 3]])


def test_short_initial_state_is_zero_padded_with_warning():
    with pytest.warns(Warning):
        res = input_output_response(
            holding_system(3), np.arange(2), 0, [1.0, 2.0])
    # [1, 2] padded to [1, 2, 0]
    np.testing.assert_allclose(res.states, [[1, 1], [2, 2], [0, 0]])


def test_padding_after_final_zero_does_not_warn():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = input_output_response(
            holding_system(4), np.arange(2), 0, [np.array([1, 2]), 0])
    assert not [w for w in record if issubclass(w.category, UserWarning)]
    # [1, 2, 0] padded to [1, 2, 0, 0]
    np.testing.assert_allclose(res.states, [[1, 1], [2, 2], [0, 0], [0, 0]])


def test_params_override_system_defaults():
    sys = NonlinearIOSystem(
        lambda t, x, u, params: params['a'] * x + params['b'],
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1, dt=True,
        params={'a': 0.5, 'b': 1.0})
    res = input_output_response(
        sys, np.arange(3), 0, 1.0, params={'a': 3.0})
    # a = 3, b = 1: 1; 3*1+1 = 4; 3*4+1 = 13
    np.testing.assert_allclose(res.outputs, [1, 4, 13])
    assert res.params['a'] == 3.0


def test_signal_names_become_labels():
    sys = scalar_discrete()
    named = NonlinearIOSystem(
        sys.updfcn, sys.outfcn, inputs=['force'], outputs=['position'],
        states=['z'], dt=True)
    res = input_output_response(named, np.arange(3))
    assert list(res.input_labels) == ['force']
    assert list(res.output_labels) == ['position']
    assert list(res.state_labels) == ['z']


def test_list_of_systems_returns_list_of_responses():
    res = input_output_response(
        [scalar_discrete(), scalar_discrete()], np.arange(3), 1.0)
    assert len(res) == 2
    for r in res:
        # 0; 1; 1.5
        np.testing.assert_allclose(r.outputs, [0, 1, 1.5])


def finite_escape():
    # dx/dt = x^2 with x(0) = 1 has x = 1/(1 - t), unbounded at t = 1
    return NonlinearIOSystem(
        lambda t, x, u, params: x**2,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1)


def test_integration_failure_raises_runtime_error():
    with pytest.raises(RuntimeError):
        input_output_response(finite_escape(), np.linspace(0, 2, 11), 0, 1.0)


def test_ignore_errors_reports_failure():
    res = input_output_response(
        finite_escape(), np.linspace(0, 2, 11), 0, 1.0, ignore_errors=True)
    assert res.success is False or res.success == False  # noqa: E712
    assert res.message


def test_non_io_system_raises_type_error():
    with pytest.raises(TypeError):
        input_output_response(object(), np.arange(3))


def test_discrete_time_step_mismatch_raises_value_error():
    # spacing 0.25 is neither equal to nor a multiple of dt = 0.1
    with pytest.raises(ValueError):
        input_output_response(scalar_discrete(dt=0.1), [0, 0.25, 0.5], 1.0)


# LOOKS WRONG: "If the system is SISO and `squeeze` is not True, the array is 1D", I would expect "is not False", since squeeze=True asks for 1D and the next sentence gives 2D for squeeze=False.
# LOOKS WRONG: the Notes name a `solve_ivp_keywords` parameter, I would expect `solve_ivp_kwargs`, which is the name in the signature and parameter list.

# NOT SETTLED: how a continuous-time input is defined between the points of `timepts`; is it linearly interpolated, held constant (zero-order hold), or something else?
