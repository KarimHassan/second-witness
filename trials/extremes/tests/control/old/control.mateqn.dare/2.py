import numpy as np
import pytest

from control.mateqn import dare

SQRT3 = np.sqrt(3.0)
SQRT5 = np.sqrt(5.0)


@pytest.fixture(params=[None, "scipy", "slycot"])
def method(request):
    if request.param == "slycot":
        pytest.importorskip("slycot")
    return request.param


def m(value):
    return np.array([[value]], dtype=float)


def check_scalar(result, x, l, g):
    X, L, G = result
    np.testing.assert_allclose(np.asarray(X), [[x]], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(L), [l], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(G), [[g]], rtol=1e-9, atol=1e-10)


def check_general(result, A, B, Q, R, S, E):
    X, L, G = (np.asarray(v) for v in result)
    n, k = B.shape
    assert X.shape == (n, n)
    assert L.shape == (n,)
    assert G.shape == (k, n)
    np.testing.assert_allclose(X, X.T, atol=1e-8)

    # G = (B'XB + R)^-1 (B'XA + S')
    expected_G = np.linalg.solve(B.T @ X @ B + R, B.T @ X @ A + S.T)
    np.testing.assert_allclose(G, expected_G, rtol=1e-8, atol=1e-10)

    # A'XA - E'XE - (A'XB + S) G + Q = 0
    residual = A.T @ X @ A - E.T @ X @ E - (A.T @ X @ B + S) @ expected_G + Q
    np.testing.assert_allclose(residual, np.zeros((n, n)), atol=1e-8)

    # L = eig(A - BG, E) = eig(E^-1 (A - BG)); compare characteristic
    # polynomials so that the ordering of L does not matter
    expected_L = np.linalg.eigvals(np.linalg.solve(E, A - B @ G))
    np.testing.assert_allclose(np.poly(L), np.poly(expected_L), atol=1e-8)

    # default is the stabilizing solution: inside the unit circle
    assert np.all(np.abs(L) < 1)


def test_scalar_unit_system(method):
    # x - x - x^2/(x+1) + 1 = 0  ->  x^2 - x - 1 = 0  ->  x = (1+sqrt5)/2
    # g = x/(x+1) = (sqrt5-1)/2
    # l = 1 - g = (3-sqrt5)/2
    result = dare(m(1), m(1), m(1), m(1), method=method)
    check_scalar(result, (1 + SQRT5) / 2, (3 - SQRT5) / 2, (SQRT5 - 1) / 2)


def test_scalar_unstable_plant(method):
    # 4x - x - 4x^2/(x+1) + 1 = 0  ->  x^2 - 4x - 1 = 0
    # stabilizing root x = 2 + sqrt5
    # g = 2x/(x+1) = (1+sqrt5)/2
    # l = 2 - g = (3-sqrt5)/2
    result = dare(m(2), m(1), m(1), m(1), method=method)
    check_scalar(result, 2 + SQRT5, (3 - SQRT5) / 2, (1 + SQRT5) / 2)


def test_scalar_cross_term(method):
    # 4x - x - (2x+1)^2/(x+1) + 3 = 0  ->  x^2 - 2x - 2 = 0  ->  x = 1 + sqrt3
    # g = (2x+1)/(x+1) = (3+2sqrt3)/(2+sqrt3) = sqrt3
    # l = 2 - sqrt3
    result = dare(m(2), m(1), m(3), m(1), S=m(1), method=method)
    check_scalar(result, 1 + SQRT3, 2 - SQRT3, SQRT3)


def test_scalar_descriptor(method):
    # x - 4x - x^2/(x+1) + 1 = 0  ->  4x^2 + 2x - 1 = 0  ->  x = (sqrt5-1)/4
    # g = x/(x+1) = sqrt5 - 2
    # l = (1 - g)/e = (3 - sqrt5)/2
    result = dare(m(1), m(1), m(1), m(1), E=m(2), method=method)
    check_scalar(result, (SQRT5 - 1) / 4, (3 - SQRT5) / 2, SQRT5 - 2)


def test_r_none_is_identity(method):
    # B = [1 1], R = I2:  -2x^2/(1+2x) + 1 = 0  ->  2x^2 - 2x - 1 = 0
    # x = (1+sqrt3)/2
    # g_i = x/(1+2x) = (sqrt3-1)/2
    # l = 1 - 2 g_i = 2 - sqrt3
    X, L, G = dare(m(1), np.array([[1.0, 1.0]]), m(1), None, method=method)
    np.testing.assert_allclose(X, [[(1 + SQRT3) / 2]], rtol=1e-9)
    np.testing.assert_allclose(L, [2 - SQRT3], rtol=1e-9)
    np.testing.assert_allclose(G, [[(SQRT3 - 1) / 2], [(SQRT3 - 1) / 2]],
                               rtol=1e-9)


def test_decoupled_two_state(method):
    # state 1: a=1, b=1, q=1, r=1 -> x=(1+sqrt5)/2, g=(sqrt5-1)/2
    # state 2: a=2, b=1, q=1, r=1 -> x=2+sqrt5,     g=(1+sqrt5)/2
    # both closed loop poles equal (3-sqrt5)/2
    X, L, G = dare(np.diag([1.0, 2.0]), np.eye(2), np.eye(2), np.eye(2),
                   method=method)
    np.testing.assert_allclose(
        X, np.diag([(1 + SQRT5) / 2, 2 + SQRT5]), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        G, np.diag([(SQRT5 - 1) / 2, (1 + SQRT5) / 2]), rtol=1e-8, atol=1e-10)
    # repeated eigenvalue, so allow a looser tolerance
    np.testing.assert_allclose(L, [(3 - SQRT5) / 2] * 2, rtol=1e-6)


def test_matrix_standard_equation(method):
    A = np.array([[1.1, 0.3], [0.0, 0.8]])
    B = np.array([[0.0], [1.0]])
    Q = np.array([[2.0, 0.5], [0.5, 1.0]])
    R = np.array([[1.5]])
    result = dare(A, B, Q, R, method=method)
    check_general(result, A, B, Q, R, np.zeros((2, 1)), np.eye(2))


def test_matrix_generalized_equation(method):
    A = np.array([[1.2, 0.5], [-0.3, 0.9]])
    B = np.array([[1.0, 0.0], [0.2, 1.0]])
    Q = np.array([[3.0, 0.4], [0.4, 2.0]])
    R = np.array([[2.0, 0.3], [0.3, 1.0]])
    S = np.array([[0.2, -0.1], [0.3, 0.1]])
    E = np.array([[1.0, 0.2], [0.1, 1.5]])
    result = dare(A, B, Q, R, S, E, method=method)
    check_general(result, A, B, Q, R, S, E)


def test_complex_closed_loop_eigenvalues(method):
    A = np.array([[0.9, 1.0], [-1.0, 0.9]])
    B = np.array([[0.0], [1.0]])
    Q = np.eye(2)
    R = np.array([[10.0]])
    result = dare(A, B, Q, R, method=method)
    check_general(result, A, B, Q, R, np.zeros((2, 1)), np.eye(2))


def test_slycot_non_stabilizing_solution():
    pytest.importorskip("slycot")
    # x^2 - 4x - 1 = 0, the other root x = 2 - sqrt5
    # g = 2x/(x+1) = (1-sqrt5)/2
    # l = 2 - g = (3+sqrt5)/2, outside the unit circle
    result = dare(m(2), m(1), m(1), m(1), stabilizing=False, method="slycot")
    check_scalar(result, 2 - SQRT5, (3 + SQRT5) / 2, (1 - SQRT5) / 2)


# LOOKS WRONG: "If `method` is 'slycot', unstabilized eigenvalues will be returned in the initial elements of `L`", I would expect this to be conditional on `stabilizing=False`, since the default stabilizing=True should give stable eigenvalues with slycot.
# LOOKS WRONG: R is listed as optional and "If R is None, it is set to the identity matrix", but the signature gives R no default, so I would expect `R=None` in the signature or R documented as required but accepting None.
# NOT SETTLED: "Not supported for 'scipy'" does not say what happens with stabilizing=False under scipy (or under method=None without slycot); should it raise, or be ignored and return the stabilizing solution?
