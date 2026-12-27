import numpy as np
import pytest

from filterpy.common.discretization import van_loan_discretization


def check(actual, expected, atol=1e-10):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_returns_two_arrays_of_state_size():
    F = np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    G = np.array([[0.], [0.], [1.]])
    phi, Q = van_loan_discretization(F, G, 0.1)
    assert isinstance(phi, np.ndarray)
    assert isinstance(Q, np.ndarray)
    assert phi.shape == (3, 3)
    assert Q.shape == (3, 3)


def test_docstring_example():
    F = np.array([[0, 1], [-1, 0]], dtype=float)
    G = np.array([[0.], [2.]])
    phi, Q = van_loan_discretization(F, G, 0.1)
    # printed values from the documentation (8 decimals)
    check(phi, [[0.99500417, 0.09983342],
                [-0.09983342, 0.99500417]], atol=1e-8)
    check(Q, [[0.00133067, 0.01993342],
              [0.01993342, 0.39866933]], atol=1e-8)


@pytest.mark.parametrize("dt", [0.01, 0.7, 2.0])
def test_harmonic_oscillator_closed_form(dt):
    F = np.array([[0., 1.], [-1., 0.]])
    G = np.array([[0.], [2.]])
    phi, Q = van_loan_discretization(F, G, dt)
    c, s = np.cos(dt), np.sin(dt)
    # expm(F t) = [[cos t, sin t], [-sin t, cos t]]
    check(phi, [[c, s], [-s, c]])
    # Q = int_0^dt 4 [[sin^2, sin cos], [sin cos, cos^2]] dt
    #   = [[2dt - sin 2dt, 1 - cos 2dt], [1 - cos 2dt, 2dt + sin 2dt]]
    check(Q, [[2 * dt - np.sin(2 * dt), 1 - np.cos(2 * dt)],
              [1 - np.cos(2 * dt), 2 * dt + np.sin(2 * dt)]])


def test_scalar_random_walk():
    phi, Q = van_loan_discretization(np.array([[0.]]), np.array([[3.]]), 0.5)
    # phi = e^0 = 1
    check(phi, [[1.]])
    # Q = g^2 dt = 9 * 0.5 = 4.5
    check(Q, [[4.5]])


@pytest.mark.parametrize("a", [2.0, -2.0])
def test_scalar_first_order_system(a):
    g, dt = 3.0, 0.5
    phi, Q = van_loan_discretization(np.array([[-a]]), np.array([[g]]), dt)
    # phi = e^(-a dt)
    check(phi, [[np.exp(-a * dt)]])
    # Q = g^2 (1 - e^(-2 a dt)) / (2a)
    check(Q, [[g**2 * (1 - np.exp(-2 * a * dt)) / (2 * a)]])


def test_double_integrator():
    F = np.array([[0., 1.], [0., 0.]])
    G = np.array([[0.], [2.]])
    phi, Q = van_loan_discretization(F, G, 0.5)
    # phi = [[1, dt], [0, 1]]
    check(phi, [[1., 0.5], [0., 1.]])
    # Q = 4 [[dt^3/3, dt^2/2], [dt^2/2, dt]]
    #   = 4 [[1/24, 1/8], [1/8, 1/2]] = [[1/6, 1/2], [1/2, 2]]
    check(Q, [[1 / 6, 0.5], [0.5, 2.]])


def test_multiple_noise_inputs_use_g_g_transpose():
    F = np.zeros((2, 2))
    G = np.array([[1., 2.], [0., 3.]])
    phi, Q = van_loan_discretization(F, G, 0.1)
    check(phi, np.eye(2))
    # G G^T = [[1+4, 6], [6, 9]] = [[5, 6], [6, 9]]; times dt = 0.1
    check(Q, [[0.5, 0.6], [0.6, 0.9]])


def test_shared_noise_gives_cross_covariance():
    F = np.diag([-1., -2.])
    G = np.array([[1.], [1.]])
    dt = 0.3
    phi, Q = van_loan_discretization(F, G, dt)
    # phi = diag(e^-dt, e^-2dt)
    check(phi, np.diag([np.exp(-dt), np.exp(-2 * dt)]))
    # Q_ij = (1 - e^(-(a_i + a_j) dt)) / (a_i + a_j), a = (1, 2)
    q11 = (1 - np.exp(-2 * dt)) / 2
    q12 = (1 - np.exp(-3 * dt)) / 3
    q22 = (1 - np.exp(-4 * dt)) / 4
    check(Q, [[q11, q12], [q12, q22]])


def test_covariance_is_symmetric_positive_semidefinite():
    F = np.array([[0., 1., 0.], [-2., -0.5, 1.], [0., 0., -1.]])
    G = np.array([[0., 0.], [1., 0.], [0., 0.5]])
    _, Q = van_loan_discretization(F, G, 0.4)
    check(Q, np.asarray(Q).T)
    assert np.min(np.linalg.eigvalsh(Q)) >= -1e-12


def test_two_steps_compose_into_one_double_step():
    F = np.array([[0., 1., 0.], [-2., -0.5, 1.], [0., 0., -1.]])
    G = np.array([[0., 0.], [1., 0.], [0., 0.5]])
    phi1, Q1 = van_loan_discretization(F, G, 0.2)
    phi2, Q2 = van_loan_discretization(F, G, 0.4)
    phi1, Q1 = np.asarray(phi1), np.asarray(Q1)
    # phi(2h) = phi(h) phi(h)
    check(phi2, phi1 @ phi1)
    # Q(2h) = phi(h) Q(h) phi(h)^T + Q(h)
    check(Q2, phi1 @ Q1 @ phi1.T + Q1)


def test_inputs_are_not_modified():
    F = np.array([[0., 1.], [-1., 0.]])
    G = np.array([[0.], [2.]])
    F_before, G_before = F.copy(), G.copy()
    van_loan_discretization(F, G, 0.1)
    np.testing.assert_array_equal(F, F_before)
    np.testing.assert_array_equal(G, G_before)


# LOOKS WRONG: the summary says the function returns "the sigma and Q_k", I would expect "phi (the state transition matrix) and Q_k", because the example returns phi = expm(F*dt) and "sigma" usually denotes a standard deviation or covariance.
