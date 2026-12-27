import control as ct
import control.flatsys as fs
import numpy as np
import pytest
from control.optimal import OptimalControlProblem

# Scalar plant x[k+1] = 2 x[k] + u[k], cost sum(u^2) + x_final^2.
# The state cost is only terminal, so the answer is the same whether or not
# the integral cost is also evaluated at the final time point (the best final
# input is 0 in either case).
#
# For timepts [0, 1, 2]:
#   x2 = 4 x0 + 2 u0 + u1
#   minimizing u0^2 + u1^2 + x2^2 gives u = -4 x0 * [2, 1] / (1 + 2^2 + 1^2)
#   so u0 = -4 x0 / 3 and u1 = -2 x0 / 3


def make_problem(timepts=(0, 1, 2), **kwargs):
    sys = ct.ss([[2.0]], [[1.0]], [[1.0]], [[0.0]], dt=True)
    return OptimalControlProblem(
        sys, np.array(timepts),
        lambda x, u: u @ u,
        terminal_cost=lambda x, u: x @ x,
        minimize_method="SLSQP",
        minimize_options={"ftol": 1e-14, "maxiter": 1000},
        **kwargs)


def first_input(ctrl, x):
    x = np.atleast_1d(np.array(x, dtype=float))
    return ctrl.output(0, np.zeros(ctrl.nstates), x)


def make_named_mimo_problem():
    sys = ct.ss(
        np.diag([2.0, 3.0]), np.eye(2), np.eye(2), np.zeros((2, 2)), dt=True,
        states=["pos", "vel"], inputs=["force", "torque"],
        outputs=["y0", "y1"])
    return OptimalControlProblem(
        sys, np.array([0, 1, 2]),
        lambda x, u: u @ u,
        terminal_cost=lambda x, u: x @ x,
        minimize_method="SLSQP",
        minimize_options={"ftol": 1e-14, "maxiter": 1000})


def test_returns_discrete_time_nonlinear_iosystem():
    ctrl = make_problem().create_mpc_iosystem()
    assert isinstance(ctrl, ct.NonlinearIOSystem)
    assert ct.isdtime(ctrl, strict=True)


def test_default_signal_labels_and_dimensions():
    ctrl = make_named_mimo_problem().create_mpc_iosystem()
    assert ctrl.input_labels == ["pos", "vel"]
    assert ctrl.output_labels == ["force", "torque"]
    # 2 inputs * 3 time points = 6 internal states
    assert ctrl.nstates == 6
    # default labels are x[i], i = 0..5
    assert ctrl.state_labels == [f"x[{i}]" for i in range(6)]


def test_custom_name_and_labels():
    ctrl = make_problem().create_mpc_iosystem(
        name="mpc", inputs=["meas"], outputs=["cmd"],
        states=["s0", "s1", "s2"])
    assert ctrl.name == "mpc"
    assert ctrl.input_labels == ["meas"]
    assert ctrl.output_labels == ["cmd"]
    assert ctrl.state_labels == ["s0", "s1", "s2"]


def test_one_step_horizon_output():
    ctrl = make_problem(timepts=(0, 1)).create_mpc_iosystem()
    # x1 = 2*3 + u0; minimize u0^2 + x1^2 -> u0 = -6/2 = -3
    np.testing.assert_allclose(first_input(ctrl, 3.0), [-3.0], rtol=1e-6)


def test_two_step_horizon_output_is_first_input():
    ctrl = make_problem().create_mpc_iosystem()
    # u0 = -4*3/3 = -4
    np.testing.assert_allclose(first_input(ctrl, 3.0), [-4.0], rtol=1e-6)


def test_mimo_output():
    ctrl = make_named_mimo_problem().create_mpc_iosystem()
    # Decoupled channels, gain a: x2 = a^2 x0 + a u0 + u1
    # u0 = -a^3 x0 / (1 + a^2 + 1)
    # channel 0: a=2, x0=3 -> -8*3/6 = -4
    # channel 1: a=3, x0=11 -> -27*11/11 = -27
    np.testing.assert_allclose(
        first_input(ctrl, [3.0, 11.0]), [-4.0, -27.0], rtol=1e-6)


def test_very_small_state():
    ctrl = make_problem().create_mpc_iosystem()
    # u0 = -4*3e-12/3 = -4e-12
    np.testing.assert_allclose(first_input(ctrl, 3e-12), [-4e-12], rtol=1e-6)


def test_very_large_state():
    ctrl = make_problem().create_mpc_iosystem()
    # u0 = -4*3e12/3 = -4e12
    np.testing.assert_allclose(first_input(ctrl, 3e12), [-4e12], rtol=1e-6)


def test_second_call_with_new_state():
    ctrl = make_problem().create_mpc_iosystem()
    # u0 = -4*3/3 = -4
    np.testing.assert_allclose(first_input(ctrl, 3.0), [-4.0], rtol=1e-6)
    # u0 = -4*(-6)/3 = 8
    np.testing.assert_allclose(first_input(ctrl, -6.0), [8.0], rtol=1e-6)


def test_simulated_response_to_state_sequence():
    ctrl = make_problem().create_mpc_iosystem()
    states = np.array([[3.0, -6.0, 1.5]])
    resp = ct.input_output_response(ctrl, np.array([0, 1, 2]), states)
    # u0 = -4 x/3 -> [-4, 8, -2]
    np.testing.assert_allclose(
        np.ravel(resp.outputs), [-4.0, 8.0, -2.0], rtol=1e-6)


def test_basis_coefficients_are_states():
    problem = make_problem(basis=fs.PolyFamily(3))
    ctrl = problem.create_mpc_iosystem()
    # 1 input * 3 basis functions = 3 states
    assert ctrl.nstates == 3
    # three polynomial terms can represent any inputs at three points,
    # so u0 = -4*3/3 = -4
    np.testing.assert_allclose(first_input(ctrl, 3.0), [-4.0], rtol=1e-6)


# LOOKS WRONG: defaults are said to be set via `optimal.solve_ivp_options`, expected `optimal.solve_ivp_kwargs`, because the listed parameter is `solve_ivp_kwargs`.
# LOOKS WRONG: `solve_ivp_kwargs`, `minimize_options` and `minimize_kwargs` are typed as str, expected dict, because they hold keyword options.
# NOT SETTLED: whether the integral cost is also applied at the final time point in discrete time; should the sum include timepts[-1] or stop before it?
# NOT SETTLED: the controller's next internal state; should it store the optimal inputs as computed for the current step or shifted forward by one step?
