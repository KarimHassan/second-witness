import numpy as np
import pytest
import control

from control.passivity import solve_passivity_LMI

# Definition used for expected values (indices rho, nu):
#   passivity inequality: u'y >= dV/dt + rho*y'y + nu*u'u
#   frequency form (SISO): Re G(jw) >= nu + rho*|G(jw)|^2 for all w
# The index being solved for is the largest value satisfying this.

TOL = 1e-4


def _last(solution):
    return float(np.ravel(solution)[-1])


def _proper_system():
    # G(s) = 1 + 1/(s+1) = (s+2)/(s+1)
    # Re G = (2+w^2)/(1+w^2),  |G|^2 = (4+w^2)/(1+w^2)
    return control.ss([[-1.0]], [[1.0]], [[1.0]], [[1.0]])


def _nonpassive_system():
    # G(s) = 1 - 3/(s+2) = (s-1)/(s+2)
    # Re G = (w^2-2)/(w^2+4),  |G|^2 = (w^2+1)/(w^2+4)
    return control.ss([[-2.0]], [[1.0]], [[-3.0]], [[1.0]])


def test_returns_ndarray():
    solution = solve_passivity_LMI(_proper_system(), rho=0.0)
    assert isinstance(solution, np.ndarray)


def test_input_index_with_zero_output_index():
    solution = solve_passivity_LMI(_proper_system(), rho=0.0)
    # inf_w (2+w^2)/(1+w^2) = 1 (as w -> inf)
    assert _last(solution) == pytest.approx(1.0, abs=TOL)


def test_output_index_with_zero_input_index():
    solution = solve_passivity_LMI(_proper_system(), nu=0.0)
    # inf_w Re G/|G|^2 = inf_w (2+w^2)/(4+w^2) = 2/4 = 0.5 (at w = 0)
    assert _last(solution) == pytest.approx(0.5, abs=TOL)


def test_input_index_with_nonzero_output_index():
    solution = solve_passivity_LMI(_proper_system(), rho=0.2)
    # Re G - 0.2|G|^2 = (1.2 + 0.8 w^2)/(1+w^2), inf = 0.8 (w -> inf)
    assert _last(solution) == pytest.approx(0.8, abs=TOL)


def test_output_index_with_nonzero_input_index():
    solution = solve_passivity_LMI(_proper_system(), nu=0.5)
    # (Re G - 0.5)/|G|^2 = (1.5 + 0.5 w^2)/(4+w^2), inf = 1.5/4 = 0.375
    assert _last(solution) == pytest.approx(0.375, abs=TOL)


def test_output_index_of_first_order_lag():
    # G = 3/(s+2): Re(1/G) = Re((jw+2)/3) = 2/3 for all w
    sys = control.ss([[-2.0]], [[1.0]], [[3.0]], [[0.0]])
    solution = solve_passivity_LMI(sys, nu=0.0)
    assert _last(solution) == pytest.approx(2.0 / 3.0, abs=TOL)


def test_transfer_function_input():
    # G = (s+2)/(s+1) as an LTI transfer function, nu = 1 as above
    sys = control.tf([1.0, 2.0], [1.0, 1.0])
    solution = solve_passivity_LMI(sys, rho=0.0)
    assert _last(solution) == pytest.approx(1.0, abs=TOL)


def test_negative_input_index_for_nonpassive_system():
    solution = solve_passivity_LMI(_nonpassive_system(), rho=0.0)
    # inf_w (w^2-2)/(w^2+4) = -2/4 = -0.5 (at w = 0)
    assert _last(solution) == pytest.approx(-0.5, abs=TOL)


def test_input_index_with_negative_output_index():
    solution = solve_passivity_LMI(_nonpassive_system(), rho=-3.0)
    # Re G + 3|G|^2 = (4 w^2 + 1)/(w^2+4), inf = 1/4 (at w = 0)
    assert _last(solution) == pytest.approx(0.25, abs=TOL)


def test_negative_output_index_for_unstable_system():
    # G = 1/(s-1): storage V = x^2/2 gives dV/dt = x^2 + x*u = y^2 + u*y,
    # so u*y = dV/dt - 1*y^2 and rho = -1
    sys = control.ss([[1.0]], [[1.0]], [[1.0]], [[0.0]])
    solution = solve_passivity_LMI(sys, nu=0.0)
    assert _last(solution) == pytest.approx(-1.0, abs=TOL)


def _mimo_system():
    # G = diag(1 + 1/(s+1), 2 + 1/(s+1))
    return control.ss(-np.eye(2), np.eye(2), np.eye(2), np.diag([1.0, 2.0]))


def test_mimo_input_index():
    solution = solve_passivity_LMI(_mimo_system(), rho=0.0)
    # channel infima of Re G are 1 and 2; min = 1
    assert _last(solution) == pytest.approx(1.0, abs=TOL)


def test_mimo_output_index():
    solution = solve_passivity_LMI(_mimo_system(), nu=0.0)
    # channel 1: inf (2+w^2)/(4+w^2) = 1/2
    # channel 2: inf (3+2w^2)/(9+4w^2) = 1/3; min = 1/3
    assert _last(solution) == pytest.approx(1.0 / 3.0, abs=TOL)


def test_both_indices_none_raises():
    with pytest.raises(Exception):
        solve_passivity_LMI(_proper_system(), rho=None, nu=None)


# LOOKS WRONG: "if the last element of the solution is positive, the system is passive", I would expect this only when the given index is >= 0 (and zero to count too), because (s-1)/(s+2) with rho=-3 gives nu=0.25 > 0 but is not passive.
# NOT SETTLED: When both rho and nu are given, what should the returned array contain, and how does it show that the LMI is feasible or infeasible?
