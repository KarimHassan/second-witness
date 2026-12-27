import numpy as np
import pytest
import control as ct

from control.passivity import solve_passivity_LMI

# Definitions used for the expected values (stable SISO LTI system G):
#   input feedforward index (rho = 0): nu  = inf_w Re G(jw)
#   output feedback index   (nu = 0):  rho = inf_w Re (1 / G(jw))
# The other index is always given as 0, so conventions that differ only in a
# rho*nu cross term give the same result.
# The LMI is solved numerically, so the relative tolerance is 1e-4.
RTOL = 1e-4


def first_order(a, b, c, d):
    return ct.ss([[a]], [[b]], [[c]], [[d]])


def lead_system(k=1.0):
    # G(s) = k (s + 2)/(s + 1) = k + k/(s + 1)
    return first_order(-1.0, 1.0, k, k)


def check_index(solution, expected, rtol=RTOL):
    np.testing.assert_allclose(np.ravel(solution)[-1], expected, rtol=rtol, atol=0)


def test_returns_ndarray():
    solution = solve_passivity_LMI(lead_system(), rho=0.0)
    assert isinstance(solution, np.ndarray)


def test_input_index_minimum_at_high_frequency():
    # Re G = 1 + 1/(1 + w^2), infimum as w -> inf is 1
    check_index(solve_passivity_LMI(lead_system(), rho=0.0), 1.0)


def test_output_index_minimum_at_dc():
    # Re 1/G = (2 + w^2)/(4 + w^2), minimum at w = 0 is 2/4 = 0.5
    check_index(solve_passivity_LMI(lead_system(), nu=0.0), 0.5)


def test_input_index_minimum_at_dc():
    # G = (s + 1)/(s + 2) = 1 - 1/(s + 2)
    # Re G = 1 - 2/(4 + w^2), minimum at w = 0 is 1 - 2/4 = 0.5
    sys = first_order(-2.0, 1.0, -1.0, 1.0)
    check_index(solve_passivity_LMI(sys, rho=0.0), 0.5)


def test_output_index_minimum_at_high_frequency():
    # 1/G = (s + 2)/(s + 1), Re = 1 + 1/(1 + w^2), infimum is 1
    sys = first_order(-2.0, 1.0, -1.0, 1.0)
    check_index(solve_passivity_LMI(sys, nu=0.0), 1.0)


def test_negative_input_index_for_nonpassive_system():
    # G = -2 + 1/(s + 1), Re G = -2 + 1/(1 + w^2), infimum is -2
    sys = first_order(-1.0, 1.0, 1.0, -2.0)
    check_index(solve_passivity_LMI(sys, rho=0.0), -2.0)


def test_strictly_proper_output_index():
    # G = 1/(s + 1), Re 1/G = Re (jw + 1) = 1
    sys = first_order(-1.0, 1.0, 1.0, 0.0)
    check_index(solve_passivity_LMI(sys, nu=0.0), 1.0, rtol=1e-3)


def test_transfer_function_input():
    # G = (s + 2)/(s + 1), infimum of Re G is 1
    sys = ct.tf([1.0, 2.0], [1.0, 1.0])
    check_index(solve_passivity_LMI(sys, rho=0.0), 1.0)


def mimo_system():
    # G = diag(1 + 1/(s + 1), 2 + 1/(s + 1))
    return ct.ss(-np.eye(2), np.eye(2), np.eye(2), np.diag([1.0, 2.0]))


def test_mimo_input_index():
    # channel infima of Re G are 1 and 2, the smaller is 1
    check_index(solve_passivity_LMI(mimo_system(), rho=0.0), 1.0)


def test_mimo_output_index():
    # channel 1: 1/G(0) = 1/2; channel 2: 1/G(0) = 1/3; the smaller is 1/3
    check_index(solve_passivity_LMI(mimo_system(), nu=0.0), 1.0 / 3.0)


@pytest.mark.parametrize(
    "k, expected",
    [
        (1e-12, 1e-12),  # nu = k * 1 = 1e-12
        (1e12, 1e12),    # nu = k * 1 = 1e12
    ],
)
def test_input_index_scales_with_gain(k, expected):
    check_index(solve_passivity_LMI(lead_system(k), rho=0.0), expected)


@pytest.mark.parametrize(
    "k, expected",
    [
        (1e12, 5e-13),  # rho = 0.5 / 1e12 = 5e-13
        (1e-12, 5e11),  # rho = 0.5 / 1e-12 = 5e11
    ],
)
def test_output_index_scales_inversely_with_gain(k, expected):
    check_index(solve_passivity_LMI(lead_system(k), nu=0.0), expected)


def test_second_call_solving_other_index_on_same_system():
    sys = lead_system()
    # nu = inf Re G = 1
    check_index(solve_passivity_LMI(sys, rho=0.0), 1.0)
    # rho = inf Re 1/G = 0.5
    check_index(solve_passivity_LMI(sys, nu=0.0), 0.5)
    # repeating the first request gives nu = 1 again
    check_index(solve_passivity_LMI(sys, rho=0.0), 1.0)


def test_second_call_with_changed_system():
    # nu = inf Re G = k * 1
    check_index(solve_passivity_LMI(lead_system(1.0), rho=0.0), 1.0)
    # k = 3, so nu = 3 * 1 = 3
    check_index(solve_passivity_LMI(lead_system(3.0), rho=0.0), 3.0)


def test_both_indices_none_is_rejected():
    with pytest.raises(Exception):
        solve_passivity_LMI(lead_system(), rho=None, nu=None)


# LOOKS WRONG: "the last element of the solution is positive" is given as the passivity condition; I would expect nonnegative, since a passive system such as 1/(s+1) has input index exactly 0.
# NOT SETTLED: the supply rate is not stated; is it u'y - nu u'u - rho y'y, or does u'y carry a factor such as (1 + rho*nu), which changes the result when the given index is nonzero?
# NOT SETTLED: when both rho and nu are given, what should the returned array contain, and how is infeasibility reported?
