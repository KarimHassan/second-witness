import warnings

import numpy as np
import pytest

from control.statesp import StateSpace


def evaluate(sys, x, **kwargs):
    # Squeeze so that the tests check values without assuming singleton axes.
    return np.squeeze(np.asarray(sys.horner(x, **kwargs)))


def test_first_order_at_imaginary_frequency():
    sys = StateSpace([[-1.0]], [[1.0]], [[1.0]], [[0.0]])
    # 1/(j + 1) = (1 - j)/2 = 0.5 - 0.5j
    np.testing.assert_allclose(evaluate(sys, 1j), 0.5 - 0.5j)


def test_feedthrough_is_added():
    sys = StateSpace([[-2.0]], [[3.0]], [[4.0]], [[5.0]])
    # C*B/(x - A) + D = 4*3/(1 + 2) + 5 = 9
    np.testing.assert_allclose(evaluate(sys, 1.0), 9.0)


def test_general_complex_point():
    sys = StateSpace([[-3.0]], [[1.0]], [[10.0]], [[0.0]])
    # 10/((-1 + 2j) + 3) = 10/(2 + 2j) = 10*(2 - 2j)/8 = 2.5 - 2.5j
    np.testing.assert_allclose(evaluate(sys, -1 + 2j), 2.5 - 2.5j)


def test_zero_frequency():
    sys = StateSpace([[-2.0]], [[1.0]], [[4.0]], [[0.0]])
    # 4*1/(0 + 2) = 2
    np.testing.assert_allclose(evaluate(sys, 0.0), 2.0)


def test_real_point_returns_complex_value():
    sys = StateSpace([[-2.0]], [[1.0]], [[4.0]], [[0.0]])
    result = evaluate(sys, 2.0)
    assert np.iscomplexobj(result)
    # 4/(2 + 2) = 1 + 0j
    np.testing.assert_allclose(result, 1.0 + 0.0j)


def test_second_order_coupled_states():
    sys = StateSpace([[0.0, 1.0], [-2.0, -3.0]], [[0.0], [1.0]],
                     [[1.0, 0.0]], [[0.0]])
    # H(s) = 1/(s^2 + 3s + 2); at s = 2j: 1/(-4 + 6j + 2) = 1/(-2 + 6j)
    # = (-2 - 6j)/40 = -0.05 - 0.15j
    np.testing.assert_allclose(evaluate(sys, 2j), -0.05 - 0.15j)


def test_mimo_values_and_output_input_ordering():
    sys = StateSpace([[-1.0, 0.0], [0.0, -2.0]],
                     [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]],
                     [[1.0, 0.0], [1.0, 1.0]],
                     [[0.0, 0.0, 0.0], [1.0, 0.0, -1.0]])
    result = evaluate(sys, 1.0)
    # (xI - A)^-1 = diag(1/2, 1/3)
    # (xI - A)^-1 B = [[1/2, 0, 1], [0, 1/3, 1/3]]
    # C times that = [[1/2, 0, 1], [1/2, 1/3, 4/3]]
    # plus D = [[1/2, 0, 1], [3/2, 1/3, 1/3]]
    expected = np.array([[1 / 2, 0, 1], [3 / 2, 1 / 3, 1 / 3]])
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_discrete_time_evaluates_at_z():
    sys = StateSpace([[0.5]], [[1.0]], [[1.0]], [[0.0]], 0.1)
    # H(z) = 1/(z - 0.5); at z = -1: 1/(-1.5) = -2/3
    np.testing.assert_allclose(evaluate(sys, -1.0), -2 / 3)


def test_pole_warns_by_default():
    sys = StateSpace([[2.0]], [[1.0]], [[1.0]], [[0.0]])
    # x = 2 is the eigenvalue of A, so x - A = 0
    with pytest.warns(Warning):
        sys.horner(2.0)


def test_pole_warning_can_be_disabled():
    sys = StateSpace([[2.0]], [[1.0]], [[1.0]], [[0.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sys.horner(2.0, warn_infinite=False)
    assert len(caught) == 0


def test_non_pole_does_not_warn():
    sys = StateSpace([[2.0]], [[1.0]], [[1.0]], [[0.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = evaluate(sys, 3.0)
    assert len(caught) == 0
    # 1/(3 - 2) = 1
    np.testing.assert_allclose(result, 1.0)


# LOOKS WRONG: the return type is stated as "complex", I would expect a complex array indexed by (output, input) for MIMO systems, because the transfer function of such a system is a matrix.

# NOT SETTLED: the result's shape and accepted forms of x are not given; may x be a 1-D array, and are singleton output, input or frequency axes kept in the result?
