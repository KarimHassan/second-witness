import re

import numpy as np
import pytest
from scipy.optimize import LinearConstraint

import control as ct
from control.flatsys import PolyFamily
from control.optimal import OptimalControlProblem

TIMEPTS = [0, 1, 2]
ATOL = 1e-3


def make_sys(n=1, **kwargs):
    # x[k+1] = x[k] + u[k], full state output
    return ct.ss(np.eye(n), np.eye(n), np.eye(n), np.zeros((n, n)), dt=1,
                 **kwargs)


def integral_cost(x, u):
    # Depends only on u, so the optimal u0 is the same whether or not the
    # integral cost is also summed at the final time point
    return np.dot(u, u)


def terminal_cost(x, u):
    return np.dot(x, x)


def make_problem(sys=None, timepts=TIMEPTS, **kwargs):
    sys = make_sys() if sys is None else sys
    return OptimalControlProblem(
        sys, timepts, integral_cost, terminal_cost=terminal_cost, **kwargs)


def control_at(ctrl, x, state=None):
    state = np.zeros(ctrl.nstates) if state is None else state
    return np.atleast_1d(ctrl.output(0, state, np.atleast_1d(x)))


def test_returns_discrete_time_nonlinear_iosystem():
    ctrl = make_problem().create_mpc_iosystem()
    assert isinstance(ctrl, ct.NonlinearIOSystem)
    assert ctrl.isdtime(strict=True)


def test_dimensions_single_input():
    ctrl = make_problem().create_mpc_iosystem()
    assert ctrl.ninputs == 1  # one system state
    assert ctrl.noutputs == 1  # one system input
    assert ctrl.nstates == 3  # 1 input * 3 time points


def test_dimensions_multiple_inputs():
    ctrl = make_problem(make_sys(2)).create_mpc_iosystem()
    assert ctrl.ninputs == 2  # two system states
    assert ctrl.noutputs == 2  # two system inputs
    assert ctrl.nstates == 6  # 2 inputs * 3 time points


def test_dimensions_with_basis():
    ctrl = make_problem(basis=PolyFamily(2)).create_mpc_iosystem()
    assert ctrl.nstates == 2  # 1 input * 2 basis coefficients


def test_default_labels():
    sys = make_sys(states=['pos'], inputs=['force'], outputs=['meas'])
    ctrl = make_problem(sys).create_mpc_iosystem()
    assert ctrl.input_labels == ['pos']  # system state labels
    assert ctrl.output_labels == ['force']  # system input labels
    assert ctrl.state_labels == ['x[0]', 'x[1]', 'x[2]']  # 'x[i]', 3 states


def test_default_name():
    ctrl = make_problem().create_mpc_iosystem()
    assert re.fullmatch(r'sys\[\d+\]', ctrl.name)


def test_custom_name_and_labels():
    ctrl = make_problem().create_mpc_iosystem(
        name='mpc', inputs=['meas'], outputs=['cmd'],
        states=['a', 'b', 'c'])
    assert ctrl.name == 'mpc'
    assert ctrl.input_labels == ['meas']
    assert ctrl.output_labels == ['cmd']
    assert ctrl.state_labels == ['a', 'b', 'c']


@pytest.mark.parametrize("x0, expected", [
    (3.0, -1.0),  # min u0^2 + u1^2 + (x0+u0+u1)^2 => u0 = -x0/3 = -3/3
    (-6.0, 2.0),  # -(-6)/3
    (0.0, 0.0),  # -0/3
])
def test_output_is_first_optimal_input(x0, expected):
    ctrl = make_problem().create_mpc_iosystem()
    np.testing.assert_allclose(control_at(ctrl, x0), [expected], atol=ATOL)


def test_output_shorter_horizon():
    ctrl = make_problem(timepts=[0, 1]).create_mpc_iosystem()
    # min u0^2 + (x0+u0)^2 => u0 = -x0/2 = -4/2
    np.testing.assert_allclose(control_at(ctrl, 4.0), [-2.0], atol=ATOL)


def test_output_independent_of_initial_guess_state():
    ctrl = make_problem().create_mpc_iosystem()
    u = control_at(ctrl, 3.0, state=np.array([0.5, -0.5, 0.2]))
    # convex problem, so the same minimum: -3/3
    np.testing.assert_allclose(u, [-1.0], atol=ATOL)


def test_output_multiple_inputs():
    ctrl = make_problem(make_sys(2)).create_mpc_iosystem()
    # decoupled channels: u0 = -x0/3 = [-3/3, 6/3]
    np.testing.assert_allclose(
        control_at(ctrl, [3.0, -6.0]), [-1.0, 2.0], atol=ATOL)


def test_output_with_basis():
    # quadratic basis can represent any three inputs at t = 0, 1, 2
    ctrl = make_problem(basis=PolyFamily(3)).create_mpc_iosystem()
    # -3/3
    np.testing.assert_allclose(control_at(ctrl, 3.0), [-1.0], atol=ATOL)


def test_output_respects_input_constraint():
    bound = LinearConstraint(np.array([[0, 1]]), -0.5, 0.5)
    ctrl = make_problem(
        trajectory_constraints=[bound]).create_mpc_iosystem()
    # unconstrained u0 = u1 = -1; clipped to the bound u0 = u1 = -0.5
    np.testing.assert_allclose(control_at(ctrl, 3.0), [-0.5], atol=ATOL)


def test_closed_loop_receding_horizon():
    ctrl = make_problem().create_mpc_iosystem()
    x, state = 3.0, np.zeros(ctrl.nstates)
    # u = -x/3, x+ = x + u = 2x/3
    # x = 3 -> u = -1; x = 2 -> u = -2/3; x = 4/3 -> u = -4/9
    for k, expected in enumerate([-1.0, -2/3, -4/9]):
        u = np.atleast_1d(ctrl.output(k, state, np.array([x])))
        np.testing.assert_allclose(u, [expected], atol=ATOL)
        state = np.atleast_1d(ctrl.dynamics(k, state, np.array([x])))
        x = x + u[0]


def test_input_output_response():
    ctrl = make_problem().create_mpc_iosystem()
    response = ct.input_output_response(ctrl, TIMEPTS, [[3.0, 6.0, -3.0]])
    # each sample: u = -x/3 = [-3/3, -6/3, 3/3]
    np.testing.assert_allclose(
        np.ravel(response.outputs), [-1.0, -2.0, 1.0], atol=ATOL)


def test_continuous_time_system_rejected():
    sys = ct.ss([[0]], [[1]], [[1]], [[0]])
    problem = make_problem(sys)
    with pytest.raises(Exception):
        problem.create_mpc_iosystem()


# LOOKS WRONG: the Attributes section names `constrain_ub`, I would expect `constraint_ub`, to match `constraint_lb`.
# LOOKS WRONG: the Notes name a `solve_ivp_options` default, I would expect `solve_ivp_kwargs`, which is the documented parameter.
# LOOKS WRONG: `solve_ivp_kwargs`, `minimize_options` and `minimize_kwargs` are typed as str, I would expect dict, since they hold keyword options.
# NOT SETTLED: in discrete time, "each point along the trajectory" may or may not include the final point; is integral_cost summed there in addition to terminal_cost?
# NOT SETTLED: after a controller step, is the stored input sequence the optimizer's solution as computed, or shifted one step ahead for the next solve?
