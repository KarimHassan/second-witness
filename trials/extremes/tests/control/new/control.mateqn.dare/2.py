import numpy as np
import pytest

from control.mateqn import dare

METHODS = [None, "scipy", "slycot"]
PHI = (1 + np.sqrt(5)) / 2  # positive root of x^2 - x - 1 = 0


def _require(method):
    if method == "slycot":
        pytest.importorskip("slycot")


def _m(value):
    return np.array([[value]], dtype=float)


def _assert_eigs(got, expected, atol=1e-8):
    got = list(np.asarray(got, dtype=complex))
    assert len(got) == len(expected)
    for value in expected:
        i = int(np.argmin([abs(g - value) for g in got]))
        assert abs(got.pop(i) - value) <= atol


def _check_solution(X, L, G, A, B, Q, R, S=None, E=None):
    S = np.zeros_like(B) if S is None else S
    E = np.eye(A.shape[0]) if E is None else E
    X, G = np.asarray(X), np.asarray(G)
    cross = A.T @ X @ B + S
    gain = np.linalg.solve(B.T @ X @ B + R, cross.T)
    residual = A.T @ X @ A - E.T @ X @ E - cross @ gain + Q
    scale = max(np.linalg.norm(A.T @ X @ A), np.linalg.norm(Q))
    assert np.linalg.norm(residual) <= 1e-9 * scale
    np.testing.assert_allclose(X, X.T, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(G, gain, rtol=1e-8, atol=1e-10)
    _assert_eigs(L, np.linalg.eigvals(np.linalg.solve(E, A - B @ G)))
    assert np.all(np.abs(L) < 1)


def _coupled_system():
    A = np.array([[1.1, 0.3, 0.0], [0.0, 0.9, 0.5], [0.2, 0.0, 1.2]])
    B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    Q = np.diag([2.0, 1.0, 3.0])
    R = np.array([[2.0, 0.5], [0.5, 1.0]])
    S = np.array([[0.1, 0.0], [0.0, 0.2], [0.1, 0.1]])
    E = np.array([[2.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 1.5]])
    return A, B, Q, R, S, E


@pytest.mark.parametrize("method", METHODS)
def test_scalar_golden_ratio(method):
    _require(method)
    X, L, G = dare(_m(1), _m(1), _m(1), _m(1), method=method)
    # x - x - x^2/(x+1) + 1 = 0  ->  x^2 - x - 1 = 0  ->  x = phi
    np.testing.assert_allclose(X, _m(PHI), rtol=1e-10)
    # g = x/(x+1) = phi/phi^2 = 1/phi
    np.testing.assert_allclose(G, _m(1 / PHI), rtol=1e-10)
    # l = 1 - 1/phi
    np.testing.assert_allclose(L, [1 - 1 / PHI], rtol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_unstable_plant_picks_stabilizing_root(method):
    _require(method)
    X, L, G = dare(_m(2), _m(1), _m(0), _m(1), method=method)
    # 4x - x - 4x^2/(x+1) = 0  ->  x = 0 or 3; only x = 3 stabilizes
    np.testing.assert_allclose(X, _m(3), rtol=1e-10)
    # g = 2*3/(3+1) = 1.5
    np.testing.assert_allclose(G, _m(1.5), rtol=1e-10)
    # l = 2 - 1.5 = 0.5
    np.testing.assert_allclose(L, [0.5], rtol=1e-10)


def test_return_dimensions():
    A, B, Q, R, _, _ = _coupled_system()
    X, L, G = dare(A, B, Q, R)
    assert np.asarray(X).shape == (3, 3)
    assert np.asarray(L).shape == (3,)
    assert np.asarray(G).shape == (2, 3)


@pytest.mark.parametrize("method", METHODS)
def test_decoupled_matrix_system(method):
    _require(method)
    X, L, G = dare(np.diag([2.0, 1.0]), np.eye(2), np.diag([0.0, 1.0]),
                   np.eye(2), method=method)
    # channel 1: x = 3, g = 1.5, l = 0.5; channel 2: x = phi, g = 1/phi
    np.testing.assert_allclose(X, np.diag([3, PHI]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(G, np.diag([1.5, 1 / PHI]), rtol=1e-10,
                               atol=1e-10)
    _assert_eigs(L, [0.5, 1 - 1 / PHI])


@pytest.mark.parametrize("method", METHODS)
def test_coupled_system_satisfies_equation(method):
    _require(method)
    A, B, Q, R, _, _ = _coupled_system()
    X, L, G = dare(A, B, Q, R, method=method)
    _check_solution(X, L, G, A, B, Q, R)


@pytest.mark.parametrize("method", METHODS)
def test_cross_term_scalar(method):
    _require(method)
    X, L, G = dare(_m(2), _m(1), _m(3), _m(1), _m(1), method=method)
    # 4x - x - (2x+1)^2/(x+1) + 3 = 0  ->  x^2 - 2x - 2 = 0  ->  x = 1+sqrt(3)
    np.testing.assert_allclose(X, _m(1 + np.sqrt(3)), rtol=1e-10)
    # g = (2x+1)/(x+1) = (3+2sqrt(3))/(2+sqrt(3)) = sqrt(3)
    np.testing.assert_allclose(G, _m(np.sqrt(3)), rtol=1e-10)
    # l = 2 - sqrt(3)
    np.testing.assert_allclose(L, [2 - np.sqrt(3)], rtol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_descriptor_scalar(method):
    _require(method)
    X, L, G = dare(_m(4), _m(1), _m(0), _m(1), E=_m(2), method=method)
    # 16x - 4x - 16x^2/(x+1) = 0  ->  12(x+1) = 16x  ->  x = 3
    np.testing.assert_allclose(X, _m(3), rtol=1e-10)
    # g = 4*3/(3+1) = 3
    np.testing.assert_allclose(G, _m(3), rtol=1e-10)
    # generalized eigenvalue of (a - b g, e) = (4-3)/2 = 0.5
    np.testing.assert_allclose(L, [0.5], rtol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_generalized_with_cross_term_and_e(method):
    _require(method)
    A, B, Q, R, S, E = _coupled_system()
    X, L, G = dare(A, B, Q, R, S, E, method=method)
    _check_solution(X, L, G, A, B, Q, R, S, E)


def test_r_none_is_identity():
    X, L, G = dare(np.diag([2.0, 1.0]), np.eye(2), np.diag([0.0, 1.0]), None)
    # R = I gives the two scalar solutions x = 3 and x = phi
    np.testing.assert_allclose(X, np.diag([3, PHI]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(G, np.diag([1.5, 1 / PHI]), rtol=1e-10,
                               atol=1e-10)
    _assert_eigs(L, [0.5, 1 - 1 / PHI])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_cost_weights(method, scale):
    _require(method)
    X, L, G = dare(_m(1), _m(1), _m(scale), _m(scale), method=method)
    # scaling Q and R by c scales X by c: x = c*phi
    np.testing.assert_allclose(X, _m(scale * PHI), rtol=1e-6)
    # g = c*phi/(c*phi + c) = 1/phi, l = 1 - 1/phi
    np.testing.assert_allclose(G, _m(1 / PHI), rtol=1e-6)
    np.testing.assert_allclose(L, [1 - 1 / PHI], rtol=1e-6)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("b", [1e6, 1e-6])
def test_scaled_input_units(method, b):
    _require(method)
    X, L, G = dare(_m(2), _m(b), _m(0), _m(1), method=method)
    # 3x = 4 x^2 b^2/(b^2 x + 1)  ->  x = 3/b^2 (3e-12 or 3e12)
    np.testing.assert_allclose(X, _m(3 / b**2), rtol=1e-6)
    # g = b x 2/(b^2 x + 1) = (6/b)/4 = 1.5/b
    np.testing.assert_allclose(G, _m(1.5 / b), rtol=1e-6)
    # l = 2 - b*1.5/b = 0.5
    np.testing.assert_allclose(L, [0.5], rtol=1e-6)


def test_second_call_with_changed_r():
    A, B, Q = _m(2), _m(1), _m(0)
    X1, _, _ = dare(A, B, Q, _m(1))
    X2, L2, G2 = dare(A, B, Q, _m(5))
    # x = 3r/b^2: 3 for r = 1, 15 for r = 5; g = 2*15/(15+5) = 1.5
    np.testing.assert_allclose(X1, _m(3), rtol=1e-10)
    np.testing.assert_allclose(X2, _m(15), rtol=1e-10)
    np.testing.assert_allclose(G2, _m(1.5), rtol=1e-10)
    np.testing.assert_allclose(L2, [0.5], rtol=1e-10)


def test_second_call_after_in_place_change():
    A, B, Q, R = _m(1), _m(1), _m(0), _m(1)
    A[0, 0] = 2
    X1, _, _ = dare(A, B, Q, R)
    A[0, 0] = 3
    X2, L2, G2 = dare(A, B, Q, R)
    # q = 0, b = r = 1: x = a^2 - 1, so 3 then 8
    np.testing.assert_allclose(X1, _m(3), rtol=1e-10)
    np.testing.assert_allclose(X2, _m(8), rtol=1e-10)
    # g = 3*8/9 = 8/3, l = 3 - 8/3 = 1/3
    np.testing.assert_allclose(G2, _m(8 / 3), rtol=1e-10)
    np.testing.assert_allclose(L2, [1 / 3], rtol=1e-10)


def test_second_call_with_changed_e():
    A, B, Q, R = _m(4), _m(1), _m(0), _m(1)
    dare(A, B, Q, R, E=_m(2))
    X, L, G = dare(A, B, Q, R, E=_m(1))
    # e = 1: x = a^2 - 1 = 15, g = 4*15/16 = 3.75, l = 4 - 3.75 = 0.25
    np.testing.assert_allclose(X, _m(15), rtol=1e-10)
    np.testing.assert_allclose(G, _m(3.75), rtol=1e-10)
    np.testing.assert_allclose(L, [0.25], rtol=1e-10)


# LOOKS WRONG: `R` is documented as optional (and may be None), but the signature gives it no default; I would expect `R=None`, since dare(A, B, Q) otherwise cannot be called.
# LOOKS WRONG: `stabilizing` says unstabilized eigenvalues come first in `L` whenever `method` is 'slycot'; I would expect this only for stabilizing=False, since the default True should give a stabilizing solution.

# NOT SETTLED: the result for stabilizing=False is not defined; should it return the anti-stabilizing solution X and its gain, or something else?
