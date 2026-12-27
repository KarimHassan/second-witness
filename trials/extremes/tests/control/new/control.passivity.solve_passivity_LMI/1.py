import numpy as np
import pytest
import control as ct
from control.passivity import solve_passivity_LMI

RTOL = 1e-5


def make_sys(a, c, d, dt=0):
    # G = d + c/(s - a) (or c/(z - a) in discrete time), with B = 1
    return ct.ss([[a]], [[1.0]], [[c]], [[d]], dt)


def last(solution):
    assert solution is not None
    return np.asarray(solution, dtype=float).ravel()[-1]


def input_index(sys):
    return last(solve_passivity_LMI(sys, rho=0.0))


def output_index(sys):
    return last(solve_passivity_LMI(sys, nu=0.0))


def test_solution_is_ndarray():
    solution = solve_passivity_LMI(make_sys(-1.0, 1.0, 1.0), rho=0.0)
    assert isinstance(solution, np.ndarray)


def test_input_index_high_frequency_minimum():
    # G = (s+2)/(s+1); Re G(jw) = 1 + 1/(1+w^2), infimum = 1
    np.testing.assert_allclose(
        input_index(make_sys(-1.0, 1.0, 1.0)), 1.0, rtol=RTOL)


def test_output_index_dc_minimum():
    # G = (s+2)/(s+1); Re 1/G(jw) = (2+w^2)/(4+w^2), minimum = 2/4 = 0.5
    np.testing.assert_allclose(
        output_index(make_sys(-1.0, 1.0, 1.0)), 0.5, rtol=RTOL)


def test_input_index_dc_minimum():
    # G = (s+1)/(s+2) = 1 - 1/(s+2); Re G = 1 - 2/(4+w^2), minimum = 0.5
    np.testing.assert_allclose(
        input_index(make_sys(-2.0, -1.0, 1.0)), 0.5, rtol=RTOL)


def test_output_index_high_frequency_minimum():
    # G = (s+1)/(s+2); Re 1/G = (2+w^2)/(1+w^2), infimum = 1
    np.testing.assert_allclose(
        output_index(make_sys(-2.0, -1.0, 1.0)), 1.0, rtol=RTOL)


def test_non_passive_system_has_negative_input_index():
    # G = 1 - 2/(s+1) = (s-1)/(s+1); Re G = (w^2-1)/(w^2+1), minimum = -1
    np.testing.assert_allclose(
        input_index(make_sys(-1.0, -2.0, 1.0)), -1.0, rtol=RTOL)


def test_discrete_time_input_index():
    # G = 1 + 1/(z-0.5); minimum real part at z=-1: 1 - 1/1.5 = 1/3
    np.testing.assert_allclose(
        input_index(make_sys(0.5, 1.0, 1.0, dt=1)), 1.0 / 3.0, rtol=RTOL)


def test_discrete_time_output_index():
    # 1/G = (z-0.5)/(z+0.5); minimum real part at z=1: 0.5/1.5 = 1/3
    np.testing.assert_allclose(
        output_index(make_sys(0.5, 1.0, 1.0, dt=1)), 1.0 / 3.0, rtol=RTOL)


def two_channel_system():
    # diag((s+2)/(s+1), (s+1)/(s+2))
    return ct.ss(np.diag([-1.0, -2.0]), np.eye(2),
                 np.diag([1.0, -1.0]), np.eye(2))


def test_mimo_input_index():
    # min(1, 0.5) = 0.5
    np.testing.assert_allclose(
        input_index(two_channel_system()), 0.5, rtol=RTOL)


def test_mimo_output_index():
    # min(0.5, 1) = 0.5
    np.testing.assert_allclose(
        output_index(two_channel_system()), 0.5, rtol=RTOL)


def test_transfer_function_input():
    # G = (s+2)/(s+1) as an LTI transfer function; input index = 1
    np.testing.assert_allclose(
        input_index(ct.tf([1.0, 2.0], [1.0, 1.0])), 1.0, rtol=RTOL)


@pytest.mark.parametrize("k, expected", [
    (1e-10, 1e-10),  # input index of k*(s+2)/(s+1) = k*1 = 1e-10
    (1e10, 1e10),    # k*1 = 1e10
])
def test_input_index_extreme_gain(k, expected):
    np.testing.assert_allclose(
        input_index(make_sys(-1.0, k, k)), expected, rtol=RTOL)


@pytest.mark.parametrize("k, expected", [
    (1e10, 5e-11),  # output index = 0.5/k = 0.5/1e10 = 5e-11
    (1e-10, 5e9),   # 0.5/1e-10 = 5e9
])
def test_output_index_extreme_gain(k, expected):
    np.testing.assert_allclose(
        output_index(make_sys(-1.0, k, k)), expected, rtol=RTOL)


def test_second_call_with_other_index_on_same_system():
    sys = make_sys(-1.0, 1.0, 1.0)
    # input index = 1, then output index = 0.5, then input index = 1 again
    np.testing.assert_allclose(input_index(sys), 1.0, rtol=RTOL)
    np.testing.assert_allclose(output_index(sys), 0.5, rtol=RTOL)
    np.testing.assert_allclose(input_index(sys), 1.0, rtol=RTOL)


def test_second_call_with_different_system():
    # input index of (s+2)/(s+1) is 1; of (s+1)/(s+2) is 0.5
    np.testing.assert_allclose(
        input_index(make_sys(-1.0, 1.0, 1.0)), 1.0, rtol=RTOL)
    np.testing.assert_allclose(
        input_index(make_sys(-2.0, -1.0, 1.0)), 0.5, rtol=RTOL)


def test_both_indices_none_is_rejected():
    with pytest.raises(Exception):
        solve_passivity_LMI(make_sys(-1.0, 1.0, 1.0))


# LOOKS WRONG: "if the last element of the solution is positive, the system is passive", I would expect this to also require the supplied index to be nonnegative, because a positive solved index alongside a negative supplied one does not by itself establish passivity.
# LOOKS WRONG: rho and nu are called "mutually exclusive" while only "both None" is forbidden and the summary says "and/or solves feasibility", I would expect a clear statement of whether both may be numeric, because the two readings conflict.
# NOT SETTLED: the supply rate for a nonzero supplied index is not written out, so is the cross term (1 + rho*nu)/2 or 1/2?
# NOT SETTLED: what is returned when the LMI is infeasible or when both rho and nu are given (None, an exception, or a vector, and what its last element means)?
