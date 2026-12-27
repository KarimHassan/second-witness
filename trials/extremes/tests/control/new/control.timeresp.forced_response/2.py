import numpy as np
import pytest
import control as ct
from control.timeresp import forced_response

RTOL = 1e-6


def close(got, expected, rtol=RTOL):
    got = np.asarray(got)
    expected = np.asarray(expected)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


def lag(a=1.0, k=1.0):
    # xdot = -a x + a u, y = k x
    return ct.ss([[-a]], [[a]], [[k]], [[0]])


def dlag(dt=1.0):
    # x[k+1] = 0.5 x[k] + u[k], y[k] = x[k]
    return ct.ss([[0.5]], [[1]], [[1]], [[0]], dt)


def test_continuous_step():
    t = np.linspace(0, 2, 5)
    resp = forced_response(lag(), t, np.ones(5))
    close(resp.time, t)
    close(resp.outputs, 1 - np.exp(-t))  # y = 1 - e^-t
    close(resp.states, [1 - np.exp(-t)])  # x = y
    close(np.squeeze(resp.inputs), np.ones(5))


def test_scalar_input_is_constant_array():
    t = np.linspace(0, 2, 5)
    resp = forced_response(lag(), t, 3.0)
    close(resp.outputs, 3 * (1 - np.exp(-t)))  # y = 3 (1 - e^-t)


def test_ramp_input_linear_interpolation():
    t = np.linspace(0, 2, 5)
    resp = forced_response(lag(), t, t)
    close(resp.outputs, t - 1 + np.exp(-t))  # y' = -y + t, y(0)=0


def test_free_response_default_input():
    t = np.linspace(0, 3, 7)
    resp = forced_response(lag(), t, initial_state=2.0)
    close(resp.outputs, 2 * np.exp(-t))  # y = x0 e^-t


def test_direct_feedthrough():
    sys = ct.ss([[-1]], [[1]], [[1]], [[2]])
    t = np.linspace(0, 2, 5)
    resp = forced_response(sys, t, 1.0)
    close(resp.outputs, 3 - np.exp(-t))  # y = (1 - e^-t) + 2*1


def test_transfer_function():
    t = np.linspace(0, 2, 5)
    resp = forced_response(ct.tf([1], [1, 1]), t, 1.0)
    close(resp.outputs, 1 - np.exp(-t))  # 1/(s+1) step


def test_double_integrator_vector_initial_state():
    sys = ct.ss([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0]])
    t = np.linspace(0, 2, 5)
    resp = forced_response(sys, t, 1.0, [1.0, 2.0])
    close(resp.outputs, 1 + 2 * t + t**2 / 2)  # p = p0 + v0 t + t^2/2
    close(resp.states, [1 + 2 * t + t**2 / 2, 2 + t])  # v = v0 + t


def test_scalar_initial_state_fills_all_states():
    sys = ct.ss([[-1, 0], [0, -2]], [[0], [0]], np.eye(2), [[0], [0]])
    t = np.linspace(0, 1, 5)
    resp = forced_response(sys, t, initial_state=3.0)
    close(resp.outputs, [3 * np.exp(-t), 3 * np.exp(-2 * t)])  # x0 = [3, 3]


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_input(scale):
    t = np.linspace(0, 2, 5)
    resp = forced_response(lag(), t, scale * np.ones(5))
    close(resp.outputs, scale * (1 - np.exp(-t)))  # linear in u


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_initial_state(scale):
    t = np.linspace(0, 2, 5)
    resp = forced_response(lag(), t, initial_state=scale)
    close(resp.outputs, scale * np.exp(-t))  # linear in x0


@pytest.mark.parametrize("a", [1e-12, 1e12])
def test_scaled_time_unit(a):
    t = np.linspace(0, 2, 5) / a
    resp = forced_response(lag(a), t, 1.0)
    close(resp.time, t)
    close(resp.outputs, 1 - np.exp(-np.linspace(0, 2, 5)))  # a t = 0..2


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_discrete_scaled_input(scale):
    resp = forced_response(dlag(), np.arange(4), scale * np.ones(4))
    # x = 0, 1, 0.5+1, 0.75+1 (times scale)
    close(resp.outputs, scale * np.array([0, 1, 1.5, 1.75]))


def test_discrete_step():
    resp = forced_response(dlag(), np.arange(5), 1.0)
    # 0, 1, 1.5, 1.75, 1.875
    close(resp.outputs, [0, 1, 1.5, 1.75, 1.875])
    close(resp.time, np.arange(5.0))


def test_discrete_free_response():
    resp = forced_response(dlag(), np.arange(4), 0, 2.0)
    close(resp.outputs, [2, 1, 0.5, 0.25])  # 2 * 0.5^k


@pytest.mark.parametrize("dt, step", [(0.1, 0.1), (True, 1.0)])
def test_discrete_without_timepts(dt, step):
    resp = forced_response(dlag(dt), inputs=np.array([1.0, 2.0, 3.0, 4.0]))
    close(resp.time, step * np.arange(4))  # len(U) steps of dt
    # 0, 1, 0.5+2, 1.25+3
    close(resp.outputs, [0, 1, 2.5, 4.25])


@pytest.mark.parametrize("interpolate, times, out", [
    # at system rate: 0, 1, 1.5, 1.75, 1.875
    (True, [0, 0.5, 1, 1.5, 2], [0, 1, 1.5, 1.75, 1.875]),
    # only at T: samples 0, 2, 4 of the above
    (False, [0, 1, 2], [0, 1.5, 1.875]),
])
def test_discrete_interpolate_setting(interpolate, times, out):
    resp = forced_response(
        dlag(0.5), [0.0, 1.0, 2.0], np.ones(3), interpolate=interpolate)
    close(resp.time, times)
    close(resp.outputs, out)


def mimo():
    # no dynamics coupling; 2 inputs, 3 outputs, discrete
    return ct.ss(np.zeros((2, 2)), np.eye(2),
                 [[1, 0], [0, 1], [1, 1]], np.zeros((3, 2)), 1)


def test_mimo_shapes_and_values():
    u = np.array([[1, 2, 3, 4], [10, 20, 30, 40]], dtype=float)
    resp = forced_response(mimo(), np.arange(4), u)
    # x[k] = u[k-1]; third output is the sum
    close(resp.outputs,
          [[0, 1, 2, 3], [0, 10, 20, 30], [0, 11, 22, 33]])
    close(resp.states, [[0, 1, 2, 3], [0, 10, 20, 30]])
    close(resp.inputs, u)


def test_transpose():
    u = np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=float)
    t, y, x = forced_response(
        mimo(), np.arange(4), u, transpose=True, return_states=True)
    close(t, np.arange(4.0))
    close(y, [[0, 0, 0], [1, 10, 11], [2, 20, 22], [3, 30, 33]])
    close(x, [[0, 0], [1, 10], [2, 20], [3, 30]])


def test_scalar_input_fills_all_inputs():
    resp = forced_response(mimo(), np.arange(3), 2.0)
    # x[k] = [2, 2] for k >= 1; sum = 4
    close(resp.outputs, [[0, 2, 2], [0, 2, 2], [0, 4, 4]])


def test_squeeze_settings():
    t = np.arange(3)
    expected = np.array([0, 1, 1.5])  # 0, 1, 0.5+1
    close(forced_response(dlag(), t, 1.0).outputs, expected)
    close(forced_response(dlag(), t, 1.0, squeeze=False).outputs, [expected])
    close(forced_response(dlag(), t, 1.0, squeeze=True).outputs, expected)
    miso = ct.ss([[0]], [[1, 1]], [[1]], [[0, 0]], 1)
    close(forced_response(miso, t, 1.0, squeeze=True).outputs,
          [0, 2, 2])  # 1 + 1


def test_tuple_return():
    t = np.arange(3)
    result = forced_response(dlag(), t, 1.0, return_states=False)
    assert len(result) == 2
    close(result[1], [0, 1, 1.5])
    tout, yout, xout = forced_response(dlag(), t, 1.0, return_states=True)
    close(xout, [[0, 1, 1.5]])
    tout, yout, xout = forced_response(dlag(), t, 1.0, return_x=True)
    close(xout, [[0, 1, 1.5]])


def test_list_of_systems():
    t = np.linspace(0, 1, 5)
    resps = forced_response([lag(k=1), lag(k=2)], t, 1.0)
    assert len(resps) == 2
    close(resps[0].outputs, 1 - np.exp(-t))  # gain 1
    close(resps[1].outputs, 2 * (1 - np.exp(-t)))  # gain 2


def test_second_call_changed_arguments():
    sys = lag()
    t1 = np.linspace(0, 1, 5)
    t2 = np.linspace(0, 4, 5)
    close(forced_response(sys, t1, 1.0).outputs, 1 - np.exp(-t1))
    close(forced_response(sys, t2, 1.0).outputs, 1 - np.exp(-t2))
    close(forced_response(sys, t2, 5.0).outputs, 5 * (1 - np.exp(-t2)))
    # y = x0 e^-t + 5 (1 - e^-t)
    close(forced_response(sys, t2, 5.0, 2.0).outputs,
          5 - 3 * np.exp(-t2))


def test_nonlinear_params_and_second_call():
    sys = ct.nlsys(
        lambda t, x, u, params: params["p"] * x + u,
        lambda t, x, u, params: x,
        inputs=1, outputs=1, states=1, dt=1, params={"p": 0.5})
    t = np.arange(4)
    # p = 0.5: 0, 1, 1.5, 1.75
    close(forced_response(sys, t, np.ones(4)).outputs, [0, 1, 1.5, 1.75])
    # p = 2: 0, 1, 2+1, 6+1
    close(forced_response(sys, t, np.ones(4), params={"p": 2.0}).outputs,
          [0, 1, 3, 7])

# NOT SETTLED: the docs do not name the interpolation method for discrete-time inputs when T is coarser than sys.dt; is it linear or zero-order hold, and does it also apply to the internal simulation when interpolate=False?
