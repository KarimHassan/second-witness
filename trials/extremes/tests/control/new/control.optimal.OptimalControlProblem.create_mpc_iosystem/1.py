import re

import control as ct
import numpy as np
import pytest

from control.optimal import OptimalControlProblem

# The test problems use x[k+1] = x[k] + u[k], integral cost u'u and terminal
# cost x'x.  With N time points, the inputs u[0..N-2] move the final state to
# x0 + u[0] + ... + u[N-2].  Minimizing gives u[k] = -x0/N for k <= N-2.
# The integral cost has no state term, so the answer is the same whether or
# not the integral cost is also evaluated at the final time point.


def make_system(n=1, dt=1, **kwargs):
    return ct.ss(np.eye(n), np.eye(n), np.eye(n), np.zeros((n, n)), dt=dt,
                 **kwargs)


def make_problem(n=1, npts=2, system=None, **kwargs):
    system = make_system(n) if system is None else system
    return OptimalControlProblem(
        system, np.arange(npts), lambda x, u: np.dot(u, u),
        terminal_cost=lambda x, u: np.dot(x, x),
        minimize_options={'ftol': 1e-12, 'maxiter': 1000}, **kwargs)


def control_at(ctrl, x, z=None):
    z = np.zeros(ctrl.nstates) if z is None else z
    return np.ravel(ctrl.output(0, z, np.array(x, dtype=float)))


def test_returns_discrete_nonlinear_iosystem():
    ctrl = make_problem().create_mpc_iosystem()
    assert isinstance(ctrl, ct.NonlinearIOSystem)
    assert ctrl.isdtime(strict=True)


@pytest.mark.parametrize("n, npts", [(1, 2), (1, 4), (2, 3)])
def test_dimensions(n, npts):
    ctrl = make_problem(n=n, npts=npts).create_mpc_iosystem()
    assert ctrl.ninputs == n           # system state dimension
    assert ctrl.noutputs == n          # system input dimension
    assert ctrl.nstates == n * npts    # one value per input per time point


def test_default_labels():
    system = make_system(
        2, states=['pos', 'vel'], inputs=['force', 'torque'],
        outputs=['y1', 'y2'])
    ctrl = make_problem(system=system, npts=2).create_mpc_iosystem()
    assert ctrl.input_labels == ['pos', 'vel']
    assert ctrl.output_labels == ['force', 'torque']
    # 2 inputs * 2 time points = 4 states
    assert ctrl.state_labels == ['x[0]', 'x[1]', 'x[2]', 'x[3]']
    assert re.fullmatch(r'sys\[\d+\]', ctrl.name)


def test_custom_labels_and_name():
    ctrl = make_problem().create_mpc_iosystem(
        name='mpc', inputs=['meas'], outputs=['cmd'], states=['m0', 'm1'])
    assert ctrl.name == 'mpc'
    assert ctrl.input_labels == ['meas']
    assert ctrl.output_labels == ['cmd']
    assert ctrl.state_labels == ['m0', 'm1']


def test_basis_states_are_coefficients():
    ctrl = make_problem(
        npts=4, basis=ct.flatsys.PolyFamily(2)).create_mpc_iosystem()
    assert ctrl.nstates == 2    # 1 input * 2 basis coefficients


@pytest.mark.parametrize("npts, x0, expected", [
    (2, 2.0, -1.0),     # -2/2
    (3, 3.0, -1.0),     # -3/3
    (4, -8.0, 2.0),     # -(-8)/4
])
def test_output_is_first_optimal_input(npts, x0, expected):
    ctrl = make_problem(npts=npts).create_mpc_iosystem()
    np.testing.assert_allclose(control_at(ctrl, [x0]), [expected], rtol=1e-4)


def test_output_multiple_inputs():
    ctrl = make_problem(n=2).create_mpc_iosystem()
    # [-2/2, -(-6)/2]
    np.testing.assert_allclose(
        control_at(ctrl, [2.0, -6.0]), [-1.0, 3.0], rtol=1e-4)


def test_input_gain_and_weights():
    system = ct.ss([[2.0]], [[0.5]], [[1.0]], [[0.0]], dt=1)
    ocp = OptimalControlProblem(
        system, [0, 1], lambda x, u: 3 * np.dot(u, u),
        terminal_cost=lambda x, u: 4 * np.dot(x, x),
        minimize_options={'ftol': 1e-12})
    ctrl = ocp.create_mpc_iosystem()
    # min 3u^2 + 4(2*2 + 0.5u)^2: 6u + 4*(4 + 0.5u) = 0, u = -16/8 = -2
    np.testing.assert_allclose(control_at(ctrl, [2.0]), [-2.0], rtol=1e-4)


def test_closed_loop_receding_horizon():
    ctrl = make_problem().create_mpc_iosystem()
    x, z = np.array([2.0]), np.zeros(ctrl.nstates)
    applied = []
    for _ in range(3):
        u = np.ravel(ctrl.output(0, z, x))
        z = np.ravel(ctrl.dynamics(0, z, x))
        applied.append(u[0])
        x = x + u
    # u = -x/2: x = 2, 1, 0.5 gives u = -1, -0.5, -0.25
    np.testing.assert_allclose(applied, [-1.0, -0.5, -0.25], rtol=1e-3)


# The optimum is linear in x0.  A failure in the two scaled tests means the
# controller is not accurate at that scale with these solver settings.
def test_very_small_state():
    ctrl = make_problem().create_mpc_iosystem()
    # -2e-11/2 = -1e-11
    np.testing.assert_allclose(control_at(ctrl, [2e-11]), [-1e-11], rtol=1e-4)


def test_very_large_state():
    ctrl = make_problem().create_mpc_iosystem()
    # -2e11/2 = -1e11
    np.testing.assert_allclose(control_at(ctrl, [2e11]), [-1e11], rtol=1e-4)


def test_second_call_with_new_state():
    ctrl = make_problem().create_mpc_iosystem()
    # -2/2 = -1
    np.testing.assert_allclose(control_at(ctrl, [2.0]), [-1.0], rtol=1e-4)
    # -(-10)/2 = 5
    np.testing.assert_allclose(control_at(ctrl, [-10.0]), [5.0], rtol=1e-4)


def test_internal_state_does_not_change_convex_optimum():
    ctrl = make_problem().create_mpc_iosystem()
    # The problem is strictly convex, so the starting guess cannot change
    # the optimum: -2/2 = -1
    u = control_at(ctrl, [2.0], z=np.array([5.0, -3.0]))
    np.testing.assert_allclose(u, [-1.0], rtol=1e-4)


def test_second_controller_from_same_problem():
    ocp = make_problem()
    first = ocp.create_mpc_iosystem(name='first')
    control_at(first, [7.0])
    second = ocp.create_mpc_iosystem(name='second')
    assert second.name == 'second'
    # -4/2 = -2
    np.testing.assert_allclose(control_at(second, [4.0]), [-2.0], rtol=1e-4)


def test_continuous_time_not_supported():
    ocp = make_problem(system=make_system(dt=0))
    with pytest.raises(Exception):
        ocp.create_mpc_iosystem()


# LOOKS WRONG: the Notes name a default `solve_ivp_options`, I would expect `solve_ivp_kwargs`, because that is the parameter listed for the class.
# LOOKS WRONG: `solve_ivp_kwargs`, `minimize_options` and `minimize_kwargs` are typed as str, I would expect dict, because they hold keywords and options passed to SciPy.
# LOOKS WRONG: the attributes are listed as `constraint` and `constrain_ub`, I would expect a consistent spelling such as `constraint_ub` next to `constraint_lb`, because the names otherwise disagree.
# NOT SETTLED: in discrete time, is the integral cost also evaluated at the final time point, in addition to the terminal cost?
# NOT SETTLED: after an update, do the controller states hold the optimal inputs as computed or shifted by one step, and in what order for several inputs?
