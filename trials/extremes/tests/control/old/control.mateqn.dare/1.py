import numpy as np
import pytest

from control.mateqn import dare


def m(value):
    return np.array(value, dtype=float)


@pytest.fixture(params=[None, "scipy", "slycot"])
def method(request):
    if request.param == "slycot":
        pytest.importorskip("slycot")
    return request.param


def assert_same_eigenvalues(actual, expected, tol=1e-8):
    actual = np.asarray(actual)
    assert actual.ndim == 1
    remaining = list(np.asarray(expected, dtype=complex))
    assert len(actual) == len(remaining)
    for value in actual:
        i = int(np.argmin([abs(value - other) for other in remaining]))
        assert abs(value - remaining.pop(i)) < tol


def check_scalar(result, x, g, l):
    X, L, G = result
    np.testing.assert_allclose(np.asarray(X), [[x]], rtol=1e-9)
    np.testing.assert_allclose(np.asarray(G), [[g]], rtol=1e-9)
    assert_same_eigenvalues(L, [l])


def test_scalar_unstable_plant(method):
    result = dare(m([[2]]), m([[1]]), m([[1]]), m([[1]]), method=method)
    # 4x - x - 4x^2/(x+1) + 1 = 0  ->  x^2 - 4x - 1 = 0
    x = 2 + np.sqrt(5)  # stabilizing root
    g = 2 * x / (x + 1)  # (B'XB + R)^-1 B'XA
    l = 2 / (x + 1)  # A - BG = 2 - g, about 0.382
    check_scalar(result, x, g, l)


def test_scalar_integrator(method):
    result = dare(m([[1]]), m([[1]]), m([[1]]), m([[1]]), method=method)
    # x - x - x^2/(x+1) + 1 = 0  ->  x^2 - x - 1 = 0
    x = (1 + np.sqrt(5)) / 2
    g = x / (x + 1)
    l = 1 / (x + 1)  # 1 - g
    check_scalar(result, x, g, l)


def test_zero_state_weight_selects_stabilizing_solution(method):
    result = dare(m([[2]]), m([[1]]), m([[0]]), m([[1]]), method=method)
    # 3x - 4x^2/(x+1) = 0  ->  x = 0 or x = 3; only x = 3 is stabilizing
    # g = 2*3/(3+1) = 1.5, l = 2 - 1.5 = 0.5
    check_scalar(result, 3.0, 1.5, 0.5)


def test_scalar_cross_term(method):
    result = dare(m([[2]]), m([[1]]), m([[1]]), m([[1]]), S=m([[0.5]]),
                  method=method)
    # 4x - x - (2x+0.5)^2/(x+1) + 1 = 0  ->  x^2 - 2x - 0.75 = 0
    x = 1 + np.sqrt(7) / 2
    g = (2 * x + 0.5) / (x + 1)  # (B'XB + R)^-1 (B'XA + S')
    l = 1.5 / (x + 1)  # 2 - g
    check_scalar(result, x, g, l)


def test_scalar_descriptor_matrix(method):
    result = dare(m([[2]]), m([[1]]), m([[1]]), m([[1]]), E=m([[2]]),
                  method=method)
    # 4x - 4x - 4x^2/(x+1) + 1 = 0  ->  4x^2 - x - 1 = 0
    x = (1 + np.sqrt(17)) / 8
    g = 2 * x / (x + 1)
    l = 1 / (x + 1)  # (2 - g)/E = (2 - g)/2
    check_scalar(result, x, g, l)


def test_scalar_cross_term_and_descriptor(method):
    result = dare(m([[2]]), m([[1]]), m([[1]]), m([[1]]), S=m([[0.5]]),
                  E=m([[2]]), method=method)
    # 4x - 4x - (2x+0.5)^2/(x+1) + 1 = 0  ->  4x^2 + x - 0.75 = 0
    x = (-1 + np.sqrt(13)) / 8
    g = (2 * x + 0.5) / (x + 1)
    l = (2 - g) / 2  # generalized eigenvalue of (A - BG, E)
    check_scalar(result, x, g, l)


def test_r_none_is_identity(method):
    X, L, G = dare(m([[2]]), m([[1, 1]]), m([[1]]), None, method=method)
    # R = I(2): B (B'xB + I)^-1 B' = 2/(2x+1)
    # 4x - x - 8x^2/(2x+1) + 1 = 0  ->  2x^2 - 5x - 1 = 0
    x = (5 + np.sqrt(33)) / 4
    g = 2 * x / (2 * x + 1)  # each of the two inputs
    np.testing.assert_allclose(np.asarray(X), [[x]], rtol=1e-9)
    np.testing.assert_allclose(np.asarray(G), [[g], [g]], rtol=1e-9)
    assert_same_eigenvalues(L, [2 / (2 * x + 1)])  # 2 - 2g


def test_decoupled_two_state_system(method):
    I = np.eye(2)
    X, L, G = dare(np.diag([2.0, 1.0]), I, I, I, method=method)
    x1 = 2 + np.sqrt(5)  # root of x^2 - 4x - 1 = 0
    x2 = (1 + np.sqrt(5)) / 2  # root of x^2 - x - 1 = 0
    np.testing.assert_allclose(np.asarray(X), np.diag([x1, x2]),
                               rtol=1e-9, atol=1e-10)
    # g_i = a_i x_i/(x_i + 1)
    np.testing.assert_allclose(
        np.asarray(G), np.diag([2 * x1 / (x1 + 1), x2 / (x2 + 1)]),
        rtol=1e-9, atol=1e-10)
    # l_i = a_i/(x_i + 1)
    assert_same_eigenvalues(L, [2 / (x1 + 1), 1 / (x2 + 1)])


@pytest.mark.parametrize("use_s", [False, True])
@pytest.mark.parametrize("use_e", [False, True])
def test_matrix_equation_gain_and_eigenvalues(method, use_s, use_e):
    A = m([[1.2, 0.5, 0.0], [0.0, 0.9, 1.0], [0.3, 0.0, 1.5]])
    B = m([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Q = m([[3.0, 0.5, 0.0], [0.5, 2.0, 0.2], [0.0, 0.2, 1.0]])
    R = m([[2.0, 0.3], [0.3, 1.0]])
    S = m([[0.2, 0.0], [0.0, 0.1], [0.1, 0.2]])
    E = m([[1.0, 0.2, 0.0], [0.0, 1.5, 0.1], [0.1, 0.0, 0.8]])
    kwargs = {"method": method}
    if use_s:
        kwargs["S"] = S
    else:
        S = np.zeros((3, 2))
    if use_e:
        kwargs["E"] = E
    else:
        E = np.eye(3)

    X, L, G = dare(A, B, Q, R, **kwargs)
    X, G = np.asarray(X), np.asarray(G)
    assert X.shape == (3, 3)
    assert G.shape == (2, 3)

    np.testing.assert_allclose(X, X.T, atol=1e-8)
    expected_G = np.linalg.solve(B.T @ X @ B + R, B.T @ X @ A + S.T)
    np.testing.assert_allclose(G, expected_G, atol=1e-8)
    residual = (A.T @ X @ A - E.T @ X @ E
                - (A.T @ X @ B + S) @ expected_G + Q)
    np.testing.assert_allclose(residual, np.zeros((3, 3)), atol=1e-7)
    expected_L = np.linalg.eigvals(np.linalg.solve(E, A - B @ G))
    assert_same_eigenvalues(L, expected_L, tol=1e-7)
    assert np.all(np.abs(L) < 1)


def test_symmetric_kwargs_accepted(method):
    result = dare(m([[2]]), m([[1]]), m([[1]]), m([[1]]), method=method,
                  symmetric_kwargs={"atol": 1e-10})
    x = 2 + np.sqrt(5)  # root of x^2 - 4x - 1 = 0
    check_scalar(result, x, 2 * x / (x + 1), 2 / (x + 1))


# LOOKS WRONG: "R, S, E : 2D arrays, optional", I would expect R to be described as required but allowed to be None, because the signature gives R no default.
# LOOKS WRONG: "If `method` is 'slycot', unstabilized eigenvalues will be returned in the initial elements of `L`", I would expect this to be conditioned on stabilizing=False, because the default stabilizing=True should give a stabilized closed loop.
# NOT SETTLED: the result for stabilizing=False is not defined; which solution X and gain G are returned, and how many initial elements of L are unstabilized?
