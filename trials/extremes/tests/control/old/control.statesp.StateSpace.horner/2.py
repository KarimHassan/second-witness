import warnings

import numpy as np
import pytest

from control.statesp import StateSpace


def evaluate(sys, x, shape=(1, 1), **kwargs):
    # The documentation does not fix the array shape, so only the size is assumed.
    return np.asarray(sys.horner(x, **kwargs)).reshape(shape)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def first_order():
    # H(s) = 4 * 3 / (s + 2) + 5 = 12 / (s + 2) + 5
    return StateSpace([[-2.0]], [[3.0]], [[4.0]], [[5.0]])


def second_order():
    # H(s) = 1 / (s^2 + 3s + 2)
    return StateSpace([[0.0, 1.0], [-2.0, -3.0]], [[0.0], [1.0]],
                      [[1.0, 0.0]], [[0.0]])


def mimo():
    return StateSpace([[-1.0, 0.0], [0.0, -2.0]],
                      [[1.0, 0.0], [0.0, 1.0]],
                      [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                      [[1.0, 0.0], [0.0, 0.0], [0.0, -1.0]])


@pytest.mark.parametrize("s, expected", [
    (1.0, 9.0),           # 12/3 + 5 = 9
    (0.0, 11.0),          # 12/2 + 5 = 11
    (1j, 9.8 - 2.4j),     # 12(2 - j)/5 + 5 = 4.8 - 2.4j + 5
    (-1j, 9.8 + 2.4j),    # 12(2 + j)/5 + 5 = 4.8 + 2.4j + 5
    (-3.0, -7.0),         # 12/(-1) + 5 = -7
])
def test_first_order_continuous(s, expected):
    check(evaluate(first_order(), s), [[expected]])


@pytest.mark.parametrize("s, expected", [
    # s^2 + 3s + 2 = 2j + 3 + 3j + 2 = 5 + 5j; 1/(5 + 5j) = 0.1 - 0.1j
    (1 + 1j, 0.1 - 0.1j),
    # -4 + 6j + 2 = -2 + 6j; 1/(-2 + 6j) = (-2 - 6j)/40
    (2j, -0.05 - 0.15j),
    # 1 + 3 + 2 = 6
    (1.0, 1.0 / 6.0),
])
def test_second_order_continuous(s, expected):
    check(evaluate(second_order(), s), [[expected]])


@pytest.mark.parametrize("dt", [0.1, True])
@pytest.mark.parametrize("z, expected", [
    (1.0, 2.0),            # 1/(1 - 0.5) = 2
    (-1.0, -2.0 / 3.0),    # 1/(-1 - 0.5) = -2/3
    (1j, -0.4 - 0.8j),     # 1/(-0.5 + j) = (-0.5 - j)/1.25
])
def test_discrete_time_uses_z_directly(dt, z, expected):
    sys = StateSpace([[0.5]], [[1.0]], [[1.0]], [[0.0]], dt)
    check(evaluate(sys, z), [[expected]])


def test_mimo_real_point():
    # (I - A)^-1 = diag(1/2, 1/3)
    # C (I - A)^-1 = [[1/2, 2/3], [3/2, 4/3], [5/2, 2]]; then add D
    expected = [[1.5, 2.0 / 3.0],
                [1.5, 4.0 / 3.0],
                [2.5, 1.0]]
    check(evaluate(mimo(), 1.0, (3, 2)), expected)


def test_mimo_imaginary_point():
    # 1/(j + 1) = 0.5 - 0.5j; 1/(j + 2) = 0.4 - 0.2j
    # column 1 = C[:, 0] * (0.5 - 0.5j) + D[:, 0]
    # column 2 = C[:, 1] * (0.4 - 0.2j) + D[:, 1]
    expected = [[1.5 - 0.5j, 0.8 - 0.4j],
                [1.5 - 1.5j, 1.6 - 0.8j],
                [2.5 - 2.5j, 1.4 - 1.2j]]
    check(evaluate(mimo(), 1j, (3, 2)), expected)


def test_dense_system_matches_definition():
    A = np.array([[-1.0, 2.0, 0.5], [0.3, -4.0, 1.0], [1.5, -0.7, -2.0]])
    B = np.array([[1.0, 0.0], [2.0, -1.0], [0.5, 3.0]])
    C = np.array([[1.0, -2.0, 0.0], [0.0, 1.0, 4.0]])
    D = np.array([[0.5, 0.0], [-1.0, 2.0]])
    s = 0.7 + 1.3j
    # H(s) = C (sI - A)^-1 B + D
    expected = C @ np.linalg.solve(s * np.eye(3) - A, B) + D
    check(evaluate(StateSpace(A, B, C, D), s, (2, 2)), expected)


def test_static_gain_is_D():
    D = [[1.0, 2.0], [3.0, 4.0]]
    sys = StateSpace([], [], [], D)
    # no states, so H(x) = D for every x
    check(evaluate(sys, 2 + 3j, (2, 2)), D)


def test_result_is_complex():
    result = np.asarray(first_order().horner(1.0))
    assert np.iscomplexobj(result)


def test_pole_warns_by_default():
    # integrator: H(s) = 1/s has a pole at s = 0
    sys = StateSpace([[0.0]], [[1.0]], [[1.0]], [[0.0]])
    with pytest.warns(Warning):
        sys.horner(0.0)


def test_pole_no_warning_when_disabled():
    sys = StateSpace([[0.0]], [[1.0]], [[1.0]], [[0.0]])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sys.horner(0.0, warn_infinite=False)
    assert len(record) == 0


def test_regular_point_does_not_warn():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = evaluate(first_order(), 1.0)
    # 12/3 + 5 = 9
    check(result, [[9.0]])
    assert not any("pole" in str(w.message).lower()
                   or "singular" in str(w.message).lower() for w in record)


# LOOKS WRONG: the return type is stated as "complex", I would expect a complex array of outputs by inputs values, because a system with several inputs or outputs has a matrix-valued transfer function.
# LOOKS WRONG: the summary says evaluation uses "Horner's method", I would expect it to say a state-space linear solve, because the Notes name Laub's method with a Python fallback and Horner's method is a polynomial scheme.

# NOT SETTLED: the return shape for a scalar x is not given; should it be a scalar, (noutputs, ninputs), or (noutputs, ninputs, 1)?
# NOT SETTLED: the value returned at a pole is not given; should it be inf, a complex infinity with a particular imaginary part, or nan?
