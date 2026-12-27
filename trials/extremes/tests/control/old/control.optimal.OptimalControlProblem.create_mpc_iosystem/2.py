import re

import numpy as np
import pytest
import control as ct
from control.optimal import OptimalControlProblem

TOL = 1e-3


def integral_cost(x, u):
    # State cost is left out so that the answer does not depend on whether
    # the integral cost is also applied at the final time point.
    return np.sum(np.asarray(u) ** 2)


def terminal_cost(x, u):
    return np.sum(np.asarray(x) ** 2)


def make_sys(n=1, dt=1, **kwargs):
    # x[k+1] = x[k] + u[k], y = x
    return ct.ss(np.eye(n), np.eye(n), np.eye(n), np.zeros((n, n)), dt, **kwargs)


def make_problem(sys, npts=2, **kwargs):
    return OptimalControlProblem(
        sys, np.arange(npts), integral_cost, terminal_cost=terminal_cost,
        minimize_method="SLSQP", minimize_options={"ftol": 1e-12}, **kwargs)


def controller_output(ctrl, x):
    z = np.zeros(ctrl.nstates)
    return np.asarray(ctrl.output(0, z, np.asarray(x, dtype=float))).reshape(-1)


def test_returns_nonlinear_iosystem():
    ctrl = make_problem(make_sys()).create_mpc_iosystem()
    assert isinstance(ctrl, ct.NonlinearIOSystem)


def test_controller_is_discrete_time_with_system_timebase():
    ctrl = make_problem(make_sys()).create_mpc_iosystem()
    assert ctrl.isdtime(strict=True)
    assert ctrl.dt == 1


def test_dimensions():
    ctrl = make_problem(make_sys(2), npts=3).create_mpc_iosystem()
    assert ctrl.ninputs == 2  # system states
    assert ctrl.noutputs == 2  # system inputs
    assert ctrl.nstates == 6  # 2 inputs * 3 time points


def test_dimensions_when_states_and_inputs_differ():
    sys = ct.ss(np.eye(2), [[0.5], [1.0]], np.eye(2), np.zeros((2, 1)), 1)
    ctrl = make_problem(sys, npts=4).create_mpc_iosystem()
    assert ctrl.ninputs == 2  # system states
    assert ctrl.noutputs == 1  # system inputs
    assert ctrl.nstates == 4  # 1 input * 4 time points


def test_default_labels():
    sys = make_sys(2, states=["pos", "vel"], inputs=["force", "torque"])
    ctrl = make_problem(sys).create_mpc_iosystem()
    assert ctrl.input_labels == ["pos", "vel"]
    assert ctrl.output_labels == ["force", "torque"]
    # 2 inputs * 2 time points = 4 states
    assert ctrl.state_labels == ["x[0]", "x[1]", "x[2]", "x[3]"]


def test_default_name_is_generic():
    ctrl = make_problem(make_sys()).create_mpc_iosystem()
    assert re.fullmatch(r"sys\[\d+\]", ctrl.name)


def test_custom_name_and_labels():
    ctrl = make_problem(make_sys()).create_mpc_iosystem(
        name="mpc", inputs=["meas"], outputs=["cmd"], states=["m0", "m1"])
    assert ctrl.name == "mpc"
    assert ctrl.input_labels == ["meas"]
    assert ctrl.output_labels == ["cmd"]
    assert ctrl.state_labels == ["m0", "m1"]


def test_states_are_basis_coefficients():
    basis = ct.flatsys.PolyFamily(2)
    ctrl = make_problem(make_sys(), npts=4, basis=basis).create_mpc_iosystem()
    assert ctrl.nstates == 2  # 1 input * 2 basis functions
    assert ctrl.state_labels == ["x[0]", "x[1]"]


@pytest.mark.parametrize("x0", [2.0, -3.0])
def test_output_one_step_horizon(x0):
    ctrl = make_problem(make_sys()).create_mpc_iosystem()
    # min u0^2 + (x0 + u0)^2  ->  2 u0 + 2 (x0 + u0) = 0  ->  u0 = -x0/2
    np.testing.assert_allclose(
        controller_output(ctrl, [x0]), [-x0 / 2], atol=TOL)


def test_output_two_step_horizon():
    ctrl = make_problem(make_sys(), npts=3).create_mpc_iosystem()
    # min u0^2 + u1^2 + (3 + u0 + u1)^2  ->  u0 = u1 = -3/3 = -1
    np.testing.assert_allclose(controller_output(ctrl, [3.0]), [-1.0], atol=TOL)


def test_output_multivariable():
    ctrl = make_problem(make_sys(2)).create_mpc_iosystem()
    # channels decouple: u0 = -x0/2 = [-2/2, -(-4)/2] = [-1, 2]
    np.testing.assert_allclose(
        controller_output(ctrl, [2.0, -4.0]), [-1.0, 2.0], atol=TOL)


def test_simulated_output_uses_current_state():
    ctrl = make_problem(make_sys()).create_mpc_iosystem()
    T = np.array([0, 1, 2, 3])
    X = np.array([[2.0, -4.0, 1.0, 3.0]])
    resp = ct.input_output_response(ctrl, T, X)
    # u[k] = -x[k]/2 = [-1, 2, -0.5, -1.5]
    np.testing.assert_allclose(
        np.asarray(resp.outputs).reshape(-1), [-1.0, 2.0, -0.5, -1.5],
        atol=TOL)


def test_receding_horizon_closed_loop():
    ctrl = make_problem(make_sys()).create_mpc_iosystem()
    x = np.array([4.0])
    z = np.zeros(ctrl.nstates)
    history = []
    for k in range(3):
        u = np.asarray(ctrl.output(k, z, x)).reshape(-1)
        z = np.asarray(ctrl.dynamics(k, z, x)).reshape(-1)
        x = x + u
        history.append(x[0])
    # x[k+1] = x[k] - x[k]/2 = x[k]/2  ->  [2, 1, 0.5]
    np.testing.assert_allclose(history, [2.0, 1.0, 0.5], atol=3 * TOL)


def test_continuous_time_system_is_rejected():
    sys = ct.ss([[0]], [[1]], [[1]], [[0]])
    with pytest.raises(Exception):
        problem = OptimalControlProblem(
            sys, np.array([0.0, 1.0]), integral_cost,
            terminal_cost=terminal_cost)
        problem.create_mpc_iosystem()


# LOOKS WRONG: defaults are listed as `solve_ivp_options`, I would expect `solve_ivp_kwargs`, because that is the parameter name documented above it.
# LOOKS WRONG: `minimize_options`, `minimize_kwargs` and `solve_ivp_kwargs` are typed as str, I would expect dict, because they hold options and keyword arguments.
# LOOKS WRONG: the attribute is listed as `constrain_ub`, I would expect `constraint_ub`, to match `constraint_lb`.

# NOT SETTLED: does the discrete-time integral cost include the final time point, and is it scaled by the time step? Either choice can change the control the MPC system returns.
