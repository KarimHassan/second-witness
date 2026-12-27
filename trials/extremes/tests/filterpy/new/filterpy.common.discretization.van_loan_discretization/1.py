import numpy as np
import pytest

from filterpy.common.discretization import van_loan_discretization


def oscillator():
    F = np.array([[0.0, 1.0], [-1.0, 0.0]])
    G = np.array([[0.0], [2.0]])
    return F, G


def oscillator_phi(dt):
    # exp([[0,1],[-1,0]]*t) = [[cos t, sin t], [-sin t, cos t]]
    return np.array([[np.cos(dt), np.sin(dt)],
                     [-np.sin(dt), np.cos(dt)]])


def oscillator_Q(dt):
    # exp(F t) G = [2 sin t, 2 cos t]^T; integrate its outer product over 0..dt
    # Q11 = int 4 sin^2 = 2dt - sin(2dt)
    # Q12 = int 4 sin cos = 2 sin^2(dt)
    # Q22 = int 4 cos^2 = 2dt + sin(2dt)
    return np.array([[2 * dt - np.sin(2 * dt), 2 * np.sin(dt) ** 2],
                     [2 * np.sin(dt) ** 2, 2 * dt + np.sin(2 * dt)]])


def test_documented_example():
    F, G = oscillator()
    phi, Q = van_loan_discretization(F, G, 0.1)
    # cos(0.1) = 0.99500417, sin(0.1) = 0.09983342
    np.testing.assert_allclose(phi, oscillator_phi(0.1), rtol=1e-8)
    # 0.2 - sin(0.2) = 0.00133067, 2 sin^2(0.1) = 0.01993342,
    # 0.2 + sin(0.2) = 0.39866933
    np.testing.assert_allclose(Q, oscillator_Q(0.1), rtol=1e-8)


def test_longer_time_step_oscillator():
    F, G = oscillator()
    phi, Q = van_loan_discretization(F, G, 2.0)
    # same closed forms as above with dt = 2
    np.testing.assert_allclose(phi, oscillator_phi(2.0), rtol=1e-8)
    np.testing.assert_allclose(Q, oscillator_Q(2.0), rtol=1e-8)


def test_scalar_decaying_system():
    F = np.array([[-2.0]])
    G = np.array([[3.0]])
    phi, Q = van_loan_discretization(F, G, 0.5)
    # phi = exp(-2*0.5) = exp(-1)
    np.testing.assert_allclose(phi, [[np.exp(-1.0)]], rtol=1e-10)
    # Q = 3^2 * (1 - exp(-2*2*0.5)) / (2*2) = 9 * (1 - exp(-2)) / 4
    np.testing.assert_allclose(Q, [[9 * (1 - np.exp(-2.0)) / 4]], rtol=1e-10)


def test_constant_velocity_model():
    F = np.array([[0.0, 1.0], [0.0, 0.0]])
    G = np.array([[0.0], [1.0]])
    phi, Q = van_loan_discretization(F, G, 0.5)
    # phi = I + F*dt = [[1, 0.5], [0, 1]]
    np.testing.assert_allclose(phi, [[1.0, 0.5], [0.0, 1.0]],
                               rtol=1e-10, atol=1e-14)
    # Q = [[dt^3/3, dt^2/2], [dt^2/2, dt]] = [[0.125/3, 0.125], [0.125, 0.5]]
    np.testing.assert_allclose(Q, [[0.125 / 3, 0.125], [0.125, 0.5]],
                               rtol=1e-10)


def test_multiple_noise_inputs():
    F = np.zeros((2, 2))
    G = np.array([[1.0, 2.0], [3.0, 4.0]])
    phi, Q = van_loan_discretization(F, G, 0.2)
    # exp(0) = I
    np.testing.assert_allclose(phi, np.eye(2), rtol=1e-10, atol=1e-14)
    # G G^T = [[1+4, 3+8], [3+8, 9+16]] = [[5, 11], [11, 25]]; times dt = 0.2
    np.testing.assert_allclose(Q, [[1.0, 2.2], [2.2, 5.0]], rtol=1e-10)


def test_Q_is_symmetric():
    F = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, -2.0, -3.0]])
    G = np.array([[0.0], [0.0], [1.0]])
    _, Q = van_loan_discretization(F, G, 0.3)
    # Q = int exp(Ft) G G^T exp(F^T t) dt is symmetric
    np.testing.assert_allclose(Q, np.transpose(Q), rtol=1e-8)


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_noise_gain_in_other_units(scale):
    F, G = oscillator()
    phi, Q = van_loan_discretization(F, G * scale, 0.1)
    # phi does not depend on G
    np.testing.assert_allclose(phi, oscillator_phi(0.1), rtol=1e-6)
    # Q is quadratic in G: Q(scale*G) = scale^2 * Q(G), i.e. 1e-12 or 1e12 times
    np.testing.assert_allclose(Q, scale ** 2 * oscillator_Q(0.1), rtol=1e-6)


@pytest.mark.parametrize("dt", [1e-4, 1e4])
def test_very_small_and_very_large_time_step(dt):
    F = np.array([[0.0, 1.0], [0.0, 0.0]])
    G = np.array([[0.0], [1.0]])
    phi, Q = van_loan_discretization(F, G, dt)
    # phi = [[1, dt], [0, 1]]
    np.testing.assert_allclose(phi, [[1.0, dt], [0.0, 1.0]], rtol=1e-6)
    # Q11 = dt^3/3 (3.3e-13 or 3.3e11), Q12 = dt^2/2 (5e-9 or 5e7), Q22 = dt
    expected = [[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]
    np.testing.assert_allclose(Q, expected, rtol=1e-6)


def test_second_call_with_changed_dt():
    F, G = oscillator()
    van_loan_discretization(F, G, 0.1)
    phi, Q = van_loan_discretization(F, G, 0.7)
    # closed forms with dt = 0.7
    np.testing.assert_allclose(phi, oscillator_phi(0.7), rtol=1e-8)
    np.testing.assert_allclose(Q, oscillator_Q(0.7), rtol=1e-8)


def test_second_call_with_G_changed_in_place():
    F, G = oscillator()
    van_loan_discretization(F, G, 0.1)
    G *= 3.0
    _, Q = van_loan_discretization(F, G, 0.1)
    # Q is quadratic in G: 3^2 = 9 times the original
    np.testing.assert_allclose(Q, 9 * oscillator_Q(0.1), rtol=1e-8)


def test_second_call_with_F_changed_in_place():
    F, G = oscillator()
    van_loan_discretization(F, G, 0.1)
    F[1, 0] = 0.0
    phi, Q = van_loan_discretization(F, G, 0.1)
    # F is now [[0,1],[0,0]]: phi = [[1, 0.1], [0, 1]]
    np.testing.assert_allclose(phi, [[1.0, 0.1], [0.0, 1.0]],
                               rtol=1e-10, atol=1e-14)
    # G G^T = [[0,0],[0,4]]: Q = 4*[[0.001/3, 0.01/2], [0.01/2, 0.1]]
    np.testing.assert_allclose(Q, [[0.004 / 3, 0.02], [0.02, 0.4]], rtol=1e-10)


# LOOKS WRONG: the description says it returns "the sigma and Q_k", I would expect "phi (the state transition matrix) and Q_k", because the example returns phi = exp(F*dt) and sigma usually denotes a standard deviation or covariance.
