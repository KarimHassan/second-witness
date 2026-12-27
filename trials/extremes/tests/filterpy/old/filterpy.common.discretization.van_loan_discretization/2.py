import numpy as np
import pytest

from filterpy.common.discretization import van_loan_discretization


def run(F, G, dt):
    phi, Q = van_loan_discretization(F, G, dt)
    return np.asarray(phi), np.asarray(Q)


def check(actual, expected):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


def test_documented_oscillator_example():
    F = np.array([[0, 1], [-1, 0]], dtype=float)
    G = np.array([[0.0], [2.0]])
    dt = 0.1
    phi, Q = run(F, G, dt)

    c, s = np.cos(dt), np.sin(dt)
    # exp(F*dt) for a rotation generator = [[cos, sin], [-sin, cos]]
    check(phi, [[c, s], [-s, c]])
    # exp(F*t) G = [2 sin t, 2 cos t]; integrate its outer product over [0, dt]
    check(Q, [
        [2 * dt - np.sin(2 * dt),  # 4 * int sin^2 = 2dt - sin(2dt)
         2 * s**2],                # 4 * int sin*cos = 2 sin^2(dt)
        [2 * s**2,
         2 * dt + np.sin(2 * dt)],  # 4 * int cos^2 = 2dt + sin(2dt)
    ])


def test_documented_printed_values():
    F = np.array([[0, 1], [-1, 0]], dtype=float)
    G = np.array([[0.0], [2.0]])
    phi, Q = run(F, G, 0.1)

    # values printed in the documentation, to 8 decimal places
    np.testing.assert_allclose(
        phi, [[0.99500417, 0.09983342], [-0.09983342, 0.99500417]],
        rtol=0, atol=6e-9)
    np.testing.assert_allclose(
        Q, [[0.00133067, 0.01993342], [0.01993342, 0.39866933]],
        rtol=0, atol=6e-9)


@pytest.mark.parametrize("dt", [0.01, 0.5, 2.0])
def test_double_integrator(dt):
    F = np.array([[0.0, 1.0], [0.0, 0.0]])
    G = np.array([[0.0], [3.0]])
    phi, Q = run(F, G, dt)

    # F^2 = 0, so exp(F*dt) = I + F*dt
    check(phi, [[1.0, dt], [0.0, 1.0]])
    # exp(F*t) G = [3t, 3]; int [[9t^2, 9t], [9t, 9]] dt
    check(Q, [[3 * dt**3, 4.5 * dt**2],
              [4.5 * dt**2, 9 * dt]])


@pytest.mark.parametrize("a", [-0.7, 0.3, 4.0])
def test_scalar_first_order_system(a):
    b, dt = 1.5, 0.4
    phi, Q = run(np.array([[-a]]), np.array([[b]]), dt)

    # phi = exp(-a*dt)
    check(phi, [[np.exp(-a * dt)]])
    # Q = int b^2 exp(-2at) dt = b^2 (1 - exp(-2a*dt)) / (2a)
    check(Q, [[b**2 * (1 - np.exp(-2 * a * dt)) / (2 * a)]])


def test_zero_dynamics_with_more_noise_inputs_than_states():
    F = np.zeros((2, 2))
    G = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
    phi, Q = run(F, G, 0.25)

    # exp(0) = I
    check(phi, np.eye(2))
    # G G^T = [[1+4+0, 0+2+0], [0+2+0, 0+1+9]] = [[5, 2], [2, 10]], times dt
    check(Q, [[1.25, 0.5], [0.5, 2.5]])


def test_diagonal_dynamics_with_correlated_noise():
    F = np.diag([-1.0, -2.0])
    G = np.array([[1.0], [2.0]])
    dt = 0.3
    phi, Q = run(F, G, dt)

    # phi = diag(exp(-dt), exp(-2dt))
    check(phi, np.diag([np.exp(-dt), np.exp(-2 * dt)]))
    # Q_ij = g_i g_j (1 - exp(-(a_i + a_j) dt)) / (a_i + a_j)
    q11 = (1 - np.exp(-2 * dt)) / 2      # g g = 1, a+a = 2
    q12 = 2 * (1 - np.exp(-3 * dt)) / 3  # g g = 2, a+a = 3
    q22 = 4 * (1 - np.exp(-4 * dt)) / 4  # g g = 4, a+a = 4
    check(Q, [[q11, q12], [q12, q22]])


def test_no_noise_gives_zero_covariance():
    F = np.array([[0.0, 1.0], [0.0, 0.0]])
    G = np.zeros((2, 1))
    phi, Q = run(F, G, 0.7)

    # exp(F*dt) = I + F*dt
    check(phi, [[1.0, 0.7], [0.0, 1.0]])
    # G G^T = 0, so the integral is zero
    check(Q, np.zeros((2, 2)))


def test_two_half_steps_compose_to_one_full_step():
    F = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, -2.0, -0.5]])
    G = np.array([[0.0], [0.5], [1.0]])
    phi_half, Q_half = run(F, G, 0.2)
    phi_full, Q_full = run(F, G, 0.4)

    # phi(2h) = phi(h) phi(h)
    check(phi_full, phi_half @ phi_half)
    # Q(2h) = phi(h) Q(h) phi(h)^T + Q(h)
    check(Q_full, phi_half @ Q_half @ phi_half.T + Q_half)


def test_covariance_is_symmetric_positive_semidefinite():
    F = np.array([[-0.2, 1.0], [-3.0, -0.4]])
    G = np.array([[0.3], [1.2]])
    _, Q = run(F, G, 0.5)

    # Q is the covariance of the discretized noise
    np.testing.assert_allclose(Q, Q.T, rtol=0, atol=1e-12)
    assert np.all(np.linalg.eigvalsh((Q + Q.T) / 2) >= -1e-12)


def test_inputs_are_not_modified():
    F = np.array([[0.0, 1.0], [-1.0, 0.0]])
    G = np.array([[0.0], [2.0]])
    F_before, G_before = F.copy(), G.copy()
    run(F, G, 0.1)

    np.testing.assert_array_equal(F, F_before)
    np.testing.assert_array_equal(G, G_before)


# LOOKS WRONG: the description says it returns "sigma and Q_k", I would expect "Phi and Q_k", because the example names the first result phi and it is the state transition matrix, not a standard deviation or covariance.
