import numpy as np
import pytest

import control as ct
from control.passivity import solve_passivity_LMI

# Definitions used for the expected values (passivity indices of an LTI system):
#   input index nu (with rho = 0):  int u'y >= nu  int u'u
#       SISO, stable: nu = inf_w Re G(jw)
#   output index rho (with nu = 0): int u'y >= rho int y'y
#       SISO, stable, minimum phase: rho = inf_w Re 1/G(jw)
# The index is the largest value for which the inequality holds.
# The other index is always 0 here, so no cross-term convention is involved.

TOL = 1e-4


def last(solution):
    return float(np.ravel(solution)[-1])


def lead_system():
    # G(s) = 1 + 1/(s+1) = (s+2)/(s+1)
    return ct.ss([[-1.0]], [[1.0]], [[1.0]], [[1.0]])


def test_returns_ndarray():
    solution = solve_passivity_LMI(lead_system(), rho=0.0)
    assert isinstance(solution, np.ndarray)


def test_input_index_of_lead_system():
    solution = solve_passivity_LMI(lead_system(), rho=0.0)
    # Re G = 1 + 1/(1+w^2); infimum as w -> inf is 1
    assert last(solution) == pytest.approx(1.0, abs=TOL)


def test_output_index_of_lead_system():
    solution = solve_passivity_LMI(lead_system(), nu=0.0)
    # Re 1/G = (2+w^2)/(4+w^2); minimum at w = 0 is 2/4 = 0.5
    assert last(solution) == pytest.approx(0.5, abs=TOL)


def test_output_index_of_strictly_proper_lag():
    sys = ct.ss([[-2.0]], [[1.0]], [[1.0]], [[0.0]])
    solution = solve_passivity_LMI(sys, nu=0.0)
    # 1/G = s + 2, so Re 1/G = 2 at every frequency
    assert last(solution) == pytest.approx(2.0, abs=TOL)


def test_negative_input_index_for_nonpassive_system():
    # G(s) = -1 + 1/(s+1)
    sys = ct.ss([[-1.0]], [[1.0]], [[1.0]], [[-1.0]])
    solution = solve_passivity_LMI(sys, rho=0.0)
    # Re G = -1 + 1/(1+w^2); infimum as w -> inf is -1
    assert last(solution) == pytest.approx(-1.0, abs=TOL)


def test_transfer_function_input():
    sys = ct.tf([1.0, 2.0], [1.0, 1.0])
    solution = solve_passivity_LMI(sys, rho=0.0)
    # same G as the lead system: inf Re G = 1
    assert last(solution) == pytest.approx(1.0, abs=TOL)


def test_mimo_input_index():
    # G = diag(1 + 1/(s+1), 2 + 1/(s+1))
    sys = ct.ss(-np.eye(2), np.eye(2), np.eye(2), np.diag([1.0, 2.0]))
    solution = solve_passivity_LMI(sys, rho=0.0)
    # channel infima of Re G_i are 1 and 2; the system index is min = 1
    assert last(solution) == pytest.approx(1.0, abs=TOL)


def test_mimo_output_index():
    sys = ct.ss(-np.eye(2), np.eye(2), np.eye(2), np.diag([1.0, 2.0]))
    solution = solve_passivity_LMI(sys, nu=0.0)
    # channel 1: Re 1/G = (2+w^2)/(4+w^2), minimum 1/2
    # channel 2: 1/G = (s+1)/(2s+3), Re = (3+2w^2)/(9+4w^2), minimum 3/9 = 1/3
    # system index = min(1/2, 1/3) = 1/3
    assert last(solution) == pytest.approx(1.0 / 3.0, abs=TOL)


def test_both_indices_none_is_rejected():
    with pytest.raises(Exception):
        solve_passivity_LMI(lead_system(), rho=None, nu=None)


# LOOKS WRONG: "a solution exists and the last element is positive" means passive; I would expect nonnegative with the other index fixed at zero or above, since 1/(s+2) is passive with nu = 0 and a negative fixed index allows a positive solved index without showing passivity.

# NOT SETTLED: How do rho and nu combine when both are nonzero: u'y >= rho y'y + nu u'u, or (u - rho y)'(y - nu u) >= 0?
# NOT SETTLED: What is returned, and what does the last element mean, when both rho and nu are given or when the LMI is infeasible?
