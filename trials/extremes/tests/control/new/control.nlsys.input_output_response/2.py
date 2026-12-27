import warnings

import numpy as np
import pytest

import control as ct
from control.nlsys import input_output_response


def lag(**kwargs):
    """Continuous system dx/dt = (u - x) / tau, y = x."""
    def upd(t, x, u, params):
        return (u - x) / params.get('tau', 1.0)
    return ct.nlsys(upd, None, inputs=1, states=1, outputs=1, **kwargs)


def disc(dt=True, **kwargs):
    """Discrete system x[k+1] = a x[k] + u[k], y = x, with a = 0.5."""
    def upd(t, x, u, params):
        return params.get('a', 0.5) * x + u
    return ct.nlsys(upd, None, inputs=1, states=1, outputs=1, dt=dt, **kwargs)


def hold3():
    """Discrete three-state system that keeps its initial state."""
    def upd(t, x, u, params):
        return x
    return ct.nlsys(upd, None, inputs=1, states=3, outputs=3, dt=True)


def mimo():
    """Static-gain style discrete system: x[k+1] = u[k], y = x."""
    def upd(t, x, u, params):
        return u
    return ct.nlsys(upd, None, inputs=2, states=2, outputs=2, dt=True)


def tight(atol=1e-12):
    return {'rtol': 1e-10, 'atol': atol}


T4 = np.array([0.0, 1.0, 2.0, 3.0])
U4 = np.array([1.0, 2.0, 3.0, 4.0])
# x0 = 0: 0; 0.5*0+1 = 1; 0.5*1+2 = 2.5; 0.5*2.5+3 = 4.25
Y4 = np.array([0.0, 1.0, 2.5, 4.25])


def test_discrete_response_values():
    resp = input_output_response(disc(), T4, U4)
    np.testing.assert_allclose(resp.time, T4)
    np.testing.assert_allclose(resp.outputs, Y4, rtol=1e-12)
    assert resp.outputs.shape == (4,)
    assert resp.states.shape == (1, 4)
    np.testing.assert_allclose(resp.states[0], Y4, rtol=1e-12)
    np.testing.assert_allclose(np.ravel(resp.inputs), U4)


def test_continuous_step_response():
    t = np.linspace(0, 2, 5)
    resp = input_output_response(lag(), t, 2.0, solve_ivp_kwargs=tight())
    # x(t) = 2 (1 - exp(-t))
    np.testing.assert_allclose(resp.outputs, 2 * -np.expm1(-t), rtol=1e-6)


def test_default_input_is_zero_free_decay():
    t = np.linspace(0, 2, 5)
    resp = input_output_response(
        lag(), t, initial_state=3.0, solve_ivp_kwargs=tight())
    # x(t) = 3 exp(-t)
    np.testing.assert_allclose(resp.outputs, 3 * np.exp(-t), rtol=1e-6)


def test_argument_aliases():
    resp = input_output_response(disc(), T=T4, U=U4, X0=8.0)
    # 8; 0.5*8+1 = 5; 0.5*5+2 = 4.5; 0.5*4.5+3 = 5.25
    np.testing.assert_allclose(resp.outputs, [8, 5, 4.5, 5.25], rtol=1e-12)


def test_tuple_unpacking():
    t, y = input_output_response(disc(), T4, U4)
    np.testing.assert_allclose(t, T4)
    np.testing.assert_allclose(y, Y4)


@pytest.mark.parametrize('name', ['return_states', 'return_x'])
def test_tuple_unpacking_with_states(name):
    t, y, x = input_output_response(disc(), T4, U4, **{name: True})
    np.testing.assert_allclose(t, T4)
    np.testing.assert_allclose(y, Y4)
    np.testing.assert_allclose(np.ravel(x), Y4)


def test_squeeze_false_gives_2d():
    resp = input_output_response(disc(), T4, U4, squeeze=False)
    assert resp.outputs.shape == (1, 4)
    np.testing.assert_allclose(resp.outputs[0], Y4)


def test_squeeze_true_gives_1d():
    resp = input_output_response(disc(), T4, U4, squeeze=True)
    assert resp.outputs.shape == (4,)
    np.testing.assert_allclose(resp.outputs, Y4)


def test_input_list_is_stacked_and_broadcast():
    resp = input_output_response(mimo(), T4, [U4, 7.0])
    np.testing.assert_allclose(resp.inputs, [U4, [7, 7, 7, 7]])
    # y[k] = u[k-1], y[0] = 0
    np.testing.assert_allclose(resp.outputs, [[0, 1, 2, 3], [0, 7, 7, 7]])


def test_transpose():
    U = np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [4.0, 8.0]])
    resp = input_output_response(mimo(), T4, U, transpose=True)
    np.testing.assert_allclose(resp.inputs, U)
    # y[k] = u[k-1], y[0] = 0, indexed (time, output)
    np.testing.assert_allclose(
        resp.outputs, [[0, 0], [1, 5], [2, 6], [3, 7]])


def test_initial_state_list_flattened_and_padded_with_warning():
    with pytest.warns(UserWarning):
        resp = input_output_response(
            hold3(), T4, initial_state=[np.array([1.0]), 2.0])
    np.testing.assert_allclose(
        resp.states, np.outer([1, 2, 0], np.ones(4)))


def test_initial_state_padding_with_final_zero_does_not_warn():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        resp = input_output_response(
            hold3(), T4, initial_state=[5.0, 0.0])
    assert not [w for w in record if issubclass(w.category, UserWarning)]
    np.testing.assert_allclose(
        resp.states, np.outer([5, 0, 0], np.ones(4)))


def test_evaluation_times():
    t = np.linspace(0, 2, 5)
    te = np.array([0.25, 0.8, 1.7])
    resp = input_output_response(
        lag(), t, 1.0, evaluation_times=te, solve_ivp_kwargs=tight())
    np.testing.assert_allclose(resp.time, te)
    # x(t) = 1 - exp(-t)
    np.testing.assert_allclose(resp.outputs, -np.expm1(-te), rtol=1e-6)


def test_t_eval_alias():
    t = np.linspace(0, 2, 5)
    te = np.array([0.5, 1.5])
    resp = input_output_response(
        lag(), t, 1.0, t_eval=te, solve_ivp_kwargs=tight())
    np.testing.assert_allclose(resp.time, te)
    np.testing.assert_allclose(resp.outputs, -np.expm1(-te), rtol=1e-6)


def test_solve_ivp_method():
    t = np.linspace(0, 2, 5)
    resp = input_output_response(
        lag(), t, 1.0, solve_ivp_method='LSODA', solve_ivp_kwargs=tight())
    np.testing.assert_allclose(resp.outputs, -np.expm1(-t), rtol=1e-6)


def test_params_override_and_are_reported():
    resp = input_output_response(disc(), T4, U4, params={'a': 2.0})
    # 0; 0+1 = 1; 2*1+2 = 4; 2*4+3 = 11
    np.testing.assert_allclose(resp.outputs, [0, 1, 4, 11], rtol=1e-12)
    assert resp.params['a'] == 2.0


def test_second_call_with_new_params_then_defaults():
    sys = disc()
    first = input_output_response(sys, T4, U4, params={'a': 2.0})
    second = input_output_response(sys, T4, U4, params={'a': 1.0})
    third = input_output_response(sys, T4, U4)
    np.testing.assert_allclose(first.outputs, [0, 1, 4, 11])
    # a = 1: running sum 0, 1, 3, 6
    np.testing.assert_allclose(second.outputs, [0, 1, 3, 6])
    np.testing.assert_allclose(third.outputs, Y4)


def test_second_call_with_new_input_and_initial_state():
    sys = disc()
    input_output_response(sys, T4, U4)
    resp = input_output_response(sys, T4, 2.0, initial_state=4.0)
    # 4; 0.5*4+2 = 4; stays at 4
    np.testing.assert_allclose(resp.outputs, [4, 4, 4, 4])


@pytest.mark.parametrize('scale', [1e-12, 1e12])
def test_discrete_scaled_amplitude(scale):
    resp = input_output_response(disc(), T4, U4 * scale)
    # linear system: output scales with the input
    np.testing.assert_allclose(resp.outputs, Y4 * scale, rtol=1e-6)


@pytest.mark.parametrize('scale', [1e-12, 1e12])
def test_continuous_scaled_amplitude(scale):
    t = np.linspace(0, 2, 5)
    resp = input_output_response(
        lag(), t, 3 * scale, solve_ivp_kwargs=tight(atol=1e-12 * scale))
    # x(t) = 3 scale (1 - exp(-t))
    np.testing.assert_allclose(
        resp.outputs, 3 * scale * -np.expm1(-t), rtol=1e-6)


@pytest.mark.parametrize('tau', [1e-12, 1e12])
def test_continuous_scaled_time(tau):
    s = np.linspace(0, 2, 5)
    resp = input_output_response(
        lag(), s * tau, 1.0, params={'tau': tau}, solve_ivp_kwargs=tight())
    # x(t) = 1 - exp(-t/tau), with t/tau = s
    np.testing.assert_allclose(resp.outputs, -np.expm1(-s), rtol=1e-6)


def test_signal_names_become_labels():
    sys = disc()
    named = ct.nlsys(
        sys.updfcn, None, inputs=['force'], states=['pos'],
        outputs=['meas'], dt=True)
    resp = input_output_response(named, T4, U4)
    assert list(resp.input_labels) == ['force']
    assert list(resp.state_labels) == ['pos']
    assert list(resp.output_labels) == ['meas']


def test_list_of_systems():
    resps = input_output_response([disc(), disc()], T4, U4)
    assert len(resps) == 2
    for resp in resps:
        np.testing.assert_allclose(resp.outputs, Y4)


def blowup():
    def upd(t, x, u, params):
        return x**2
    return ct.nlsys(upd, None, inputs=1, states=1, outputs=1)


def test_solver_failure_raises_runtime_error():
    # x(t) = 1/(1 - t) diverges at t = 1
    with pytest.raises(RuntimeError):
        input_output_response(
            blowup(), np.linspace(0, 2, 5), initial_state=1.0)


def test_solver_failure_ignored():
    resp = input_output_response(
        blowup(), np.linspace(0, 2, 5), initial_state=1.0,
        ignore_errors=True)
    assert resp.success is False
    assert resp.message


def test_non_io_system_raises_type_error():
    with pytest.raises(TypeError):
        input_output_response("not a system", T4, U4)


def test_discrete_time_step_mismatch_raises():
    with pytest.raises(ValueError):
        input_output_response(disc(dt=1.0), np.array([0.0, 0.3, 0.6]), 1.0)


# LOOKS WRONG: "If the system is SISO and `squeeze` is not True, the array is 1D", I would expect "not False", because the squeeze parameter says False gives a 2D array even for SISO.
# LOOKS WRONG: the Notes name a `solve_ivp_keywords` parameter, I would expect `solve_ivp_kwargs`, because that is the name in the signature and in Other Parameters.

# NOT SETTLED: how a continuous-time input is defined between the points of `timepts`; should it be linearly interpolated, held constant, or something else?
# NOT SETTLED: a single nonzero number as `initial_state` for a multi-state system; should it set only the first state (zero padding) or every state?
