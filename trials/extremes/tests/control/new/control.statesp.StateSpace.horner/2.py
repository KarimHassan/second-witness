import warnings

import numpy as np
import pytest

from control.statesp import StateSpace


def check(got, expected):
    # Relative tolerance only, so that tiny wrong values are not hidden.
    # squeeze: the documentation does not give the shape of the result.
    np.testing.assert_allclose(
        np.squeeze(got), np.asarray(expected, dtype=complex),
        rtol=1e-6, atol=0)


def second_order(D=0.0, dt=0):
    # H(s) = 1 / (s^2 + 3 s + 2) + D
    return StateSpace([[0, 1], [-2, -3]], [[0], [1]], [[1, 0]], [[D]], dt)


def first_order(a=-2.0, b=1.0, c=3.0, d=0.0):
    # H(s) = c b / (s - a) + d
    return StateSpace([[a]], [[b]], [[c]], [[d]])


def test_siso_imaginary_frequency():
    # s = j: s^2 + 3s + 2 = 1 + 3j; 1/(1+3j) = (1-3j)/10 = 0.1 - 0.3j
    check(second_order().horner(1j), 0.1 - 0.3j)


def test_siso_general_complex_point():
    # s = 1+j: s^2 = 2j, 3s = 3+3j, sum with 2 = 5+5j
    # 1/(5+5j) = (5-5j)/50 = 0.1 - 0.1j
    check(second_order().horner(1 + 1j), 0.1 - 0.1j)


def test_siso_zero_frequency():
    # s = 0: 1/2 = 0.5
    check(second_order().horner(0), 0.5)


def test_siso_with_feedthrough():
    # 0.1 - 0.3j + D, D = 5: 5.1 - 0.3j
    check(second_order(D=5.0).horner(1j), 5.1 - 0.3j)


def test_discrete_time_evaluated_at_z():
    # H(z) = 2*1/(z - 0.5) + 1, z = j
    # 2/(-0.5+j) = 2(-0.5-j)/1.25 = -0.8 - 1.6j; plus 1 = 0.2 - 1.6j
    sys = StateSpace([[0.5]], [[1]], [[2]], [[1]], 0.1)
    check(sys.horner(1j), 0.2 - 1.6j)


def test_mimo_transfer_matrix():
    # s = 1: (sI-A)^-1 = diag(1/2, 1/3)
    # (sI-A)^-1 B = [[1/2, 1], [1, 4/3]]
    # C * that = [[1/2, 1], [3/2, 7/3]]
    # plus D = [[1/2, 2], [3/2, 7/3]]
    sys = StateSpace([[-1, 0], [0, -2]], [[1, 2], [3, 4]],
                     [[1, 0], [1, 1]], [[0, 1], [0, 0]])
    check(sys.horner(1), [[0.5, 2.0], [1.5, 7.0 / 3.0]])


def test_very_small_result_from_small_input_gain():
    # 3 * 1e-12 / (j + 2) = 3e-12 (2-j)/5 = 1.2e-12 - 0.6e-12j
    check(first_order(b=1e-12).horner(1j), 1.2e-12 - 0.6e-12j)


def test_very_large_result_from_large_input_gain():
    # 3 * 1e12 / (j + 2) = 3e12 (2-j)/5 = 1.2e12 - 0.6e12j
    check(first_order(b=1e12).horner(1j), 1.2e12 - 0.6e12j)


def test_very_fast_time_scale():
    # 3 / (1e12j + 2e12) = 3e-12 (2-j)/5 = 1.2e-12 - 0.6e-12j
    check(first_order(a=-2e12).horner(1e12j), 1.2e-12 - 0.6e-12j)


def test_very_slow_time_scale():
    # 3 / (1e-12j + 2e-12) = 3e12 (2-j)/5 = 1.2e12 - 0.6e12j
    check(first_order(a=-2e-12).horner(1e-12j), 1.2e12 - 0.6e12j)


def test_second_call_with_new_frequency():
    sys = second_order()
    first = sys.horner(1j)
    second = sys.horner(1 + 1j)
    # s = 1+j: 1/(5+5j) = 0.1 - 0.1j
    check(second, 0.1 - 0.1j)
    # s = j: 1/(1+3j) = 0.1 - 0.3j; must not be overwritten by the second call
    check(first, 0.1 - 0.3j)


def test_pole_warns_by_default():
    # A = 1, so x = 1 is a pole: x - A = 0
    sys = first_order(a=1.0)
    with pytest.warns(Warning):
        sys.horner(1.0)


def test_pole_warning_can_be_disabled_then_enabled():
    sys = first_order(a=1.0)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sys.horner(1.0, warn_infinite=False)
    assert not [w for w in record if issubclass(w.category, UserWarning)]
    with pytest.warns(Warning):
        sys.horner(1.0, warn_infinite=True)


# LOOKS WRONG: `horner` is documented to return `complex`, I would expect an array of transfer values indexed by output and input, because a state space system may have several of each.

# NOT SETTLED: the result's shape (including for SISO and a scalar `x`) and its value at a pole are not given; what exact array shape and what infinite or NaN value should `horner` return?
