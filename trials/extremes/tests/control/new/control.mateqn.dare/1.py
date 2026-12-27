import numpy as np
import pytest

from control.mateqn import dare

METHODS = ["scipy", "slycot", None]
PHI = (1 + np.sqrt(5)) / 2  # positive root of x^2 - x - 1 = 0


def solve(method, *args, **kwargs):
    if method == "slycot":
        pytest.importorskip("slycot")
    X, L, G = dare(*args, method=method, **kwargs)
    return np.asarray(X), np.asarray(L), np.asarray(G)


def m(value):
    return np.array([[value]], dtype=float)


def check(result, X_exp, L_exp, G_exp, rtol=1e-6):
    X, L, G = result
    assert X.shape == np.shape(X_exp)
    assert G.shape == np.shape(G_exp)
    assert L.ndim == 1
    np.testing.assert_allclose(X, X_exp, rtol=rtol)
    np.testing.assert_allclose(G, G_exp, rtol=rtol)
    np.testing.assert_allclose(
        np.sort_complex(L), np.sort_complex(L_exp), rtol=rtol)


@pytest.mark.parametrize("method", METHODS)
def test_scalar_golden_ratio(method):
    # a=b=q=r=1: x - x - x^2/(x+1) + 1 = 0  ->  x^2 - x - 1 = 0  ->  x = PHI
    # G = x/(x+1) = 1/PHI = PHI - 1;  L = 1 - G = 2 - PHI
    check(solve(method, m(1), m(1), m(1), m(1)),
          m(PHI), [2 - PHI], m(PHI - 1))


@pytest.mark.parametrize("method", METHODS)
def test_scalar_unstable_plant(method):
    # a=2, b=q=r=1: 4x - x - 4x^2/(x+1) + 1 = 0  ->  x^2 - 4x - 1 = 0
    # x = 2 + sqrt(5);  G = 2x/(x+1);  L = 2 - G = 2/(x+1)
    x = 2 + np.sqrt(5)
    check(solve(method, m(2), m(1), m(1), m(1)),
          m(x), [2 / (x + 1)], m(2 * x / (x + 1)))


@pytest.mark.parametrize("method", METHODS)
def test_decoupled_two_state(method):
    # state 1 (q=1, r=1): x = PHI, G = PHI - 1, L = 2 - PHI
    # state 2 (q=1, r=2): x^2 - x - 2 = 0 -> x = 2, G = 2/4 = .5, L = .5
    I = np.eye(2)
    check_result = solve(method, I, I, I, np.diag([1.0, 2.0]))
    X, L, G = check_result
    np.testing.assert_allclose(X, np.diag([PHI, 2.0]), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(G, np.diag([PHI - 1, 0.5]),
                               rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.sort_complex(L),
                               np.sort_complex([2 - PHI, 0.5]), rtol=1e-8)


@pytest.mark.parametrize("method", METHODS)
def test_cross_term_S(method):
    # a=b=r=1, s=.5, q=1.125, x=1:
    # 1 - 1 - (1 + .5)^2/2 + 1.125 = 0;  G = 1.5/2 = .75;  L = 1 - .75 = .25
    check(solve(method, m(1), m(1), m(1.125), m(1), S=m(0.5)),
          m(1), [0.25], m(0.75))


@pytest.mark.parametrize("method", METHODS)
def test_descriptor_E(method):
    # a=b=r=1, e=2, q=3.5, x=1: 1 - 4 - 1/2 + 3.5 = 0
    # G = 1/2;  L = (a - bG)/e = .5/2 = .25
    check(solve(method, m(1), m(1), m(3.5), m(1), E=m(2)),
          m(1), [0.25], m(0.5))


@pytest.mark.parametrize("method", METHODS)
def test_S_and_E(method):
    # a=b=r=1, e=2, s=.5, q=4.125, x=1: 1 - 4 - 1.5^2/2 + 4.125 = 0
    # G = 1.5/2 = .75;  L = (1 - .75)/2 = .125
    check(solve(method, m(1), m(1), m(4.125), m(1), S=m(0.5), E=m(2)),
          m(1), [0.125], m(0.75))


@pytest.mark.parametrize("method", METHODS)
def test_general_matrices_satisfy_equation(method):
    A = np.array([[1.1, 0.3, 0.0], [0.0, 0.9, 0.2], [0.1, 0.0, 0.5]])
    B = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    Q = np.array([[2.0, 0.2, 0.0], [0.2, 1.5, 0.1], [0.0, 0.1, 1.0]])
    R = np.array([[1.0, 0.1], [0.1, 2.0]])
    S = np.array([[0.1, 0.0], [0.0, 0.2], [0.1, 0.1]])
    E = np.array([[1.0, 0.1, 0.0], [0.0, 1.2, 0.0], [0.0, 0.1, 0.9]])

    X, L, G = solve(method, A, B, Q, R, S=S, E=E)

    # G = (B'XB + R)^-1 (B'XA + S')
    G_exp = np.linalg.solve(B.T @ X @ B + R, B.T @ X @ A + S.T)
    np.testing.assert_allclose(G, G_exp, rtol=1e-8, atol=1e-10)
    # A'XA - E'XE - (A'XB + S) G + Q = 0
    residual = A.T @ X @ A - E.T @ X @ E - (A.T @ X @ B + S) @ G_exp + Q
    np.testing.assert_allclose(residual, np.zeros((3, 3)), atol=1e-8)
    np.testing.assert_allclose(X, X.T, atol=1e-8)
    # L = generalized eigenvalues of (A - BG, E), inside the unit circle
    L_exp = np.linalg.eigvals(np.linalg.solve(E, A - B @ G))
    np.testing.assert_allclose(np.sort_complex(L), np.sort_complex(L_exp),
                               rtol=1e-7, atol=1e-10)
    assert np.all(np.abs(L) < 1)


@pytest.mark.parametrize("method", METHODS)
def test_R_none_is_identity(method):
    # R = I = 1, a=b=q=1  ->  x = PHI
    check(solve(method, m(1), m(1), m(1), None),
          m(PHI), [2 - PHI], m(PHI - 1))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1e-11, 1e11])
def test_cost_units_scale_solution(method, k):
    # q = r = k: equation is k times the q=r=1 one with x = k*PHI
    # G and L do not depend on k
    check(solve(method, m(1), m(1), m(k), m(k)),
          m(k * PHI), [2 - PHI], m(PHI - 1))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("beta", [1e-10, 1e10])
def test_input_units_scale_gain(method, beta):
    # b = beta, r = beta^2, q = 1: x = PHI (unchanged)
    # G = beta*x/(beta^2 x + beta^2) = (PHI - 1)/beta;  L = 2 - PHI
    check(solve(method, m(1), m(beta), m(1), m(beta**2)),
          m(PHI), [2 - PHI], m((PHI - 1) / beta))


@pytest.mark.parametrize("method", METHODS)
def test_second_call_after_changing_R_in_place(method):
    A, B, Q, R = m(1), m(1), m(1), m(1)
    check(solve(method, A, B, Q, R), m(PHI), [2 - PHI], m(PHI - 1))
    R[0, 0] = 2.0
    # x^2 - x - 2 = 0 -> x = 2;  G = 2/(2+2) = .5;  L = .5
    check(solve(method, A, B, Q, R), m(2), [0.5], m(0.5))


@pytest.mark.parametrize("method", METHODS)
def test_second_call_after_adding_E(method):
    A, B, Q, R = m(1), m(1), m(3.5), m(1)
    # without E: x^2 - 3.5x - 3.5 = 0
    x = (3.5 + np.sqrt(3.5**2 + 4 * 3.5)) / 2
    check(solve(method, A, B, Q, R), m(x), [1 / (x + 1)], m(x / (x + 1)))
    # with e=2: x = 1, G = .5, L = .25 (see test_descriptor_E)
    check(solve(method, A, B, Q, R, E=m(2)), m(1), [0.25], m(0.5))

# LOOKS WRONG: `stabilizing` is described only as "If `method` is 'slycot', unstabilized eigenvalues will be returned in the initial elements of `L`", I would expect it to say what True and False each do and that this applies to False, because as written it reads as if the default True returns unstabilized eigenvalues.
