import numpy as np
import pytest

from filterpy.common.discretization import van_loan_discretization


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def oscillator(dt):
    # x' = [[0,1],[-1,0]]x + [0,2]'u
    # phi = [[cos t, sin t], [-sin t, cos t]]
    # Q = integral_0^t phi(s) G G' phi(s)' ds, with phi(s)G = 2[sin s, cos s]'
    # Q11 = 4 int sin^2 = 2t - sin 2t
    # Q12 = 4 int sin cos = 2 sin^2 t
    # Q22 = 4 int cos^2 = 2t + sin 2t
    phi = np.array([[np.cos(dt), np.sin(dt)],
                    [-np.sin(dt), np.cos(dt)]])
    Q = np.array([[2*dt - np.sin(2*dt), 2*np.sin(dt)**2],
                  [2*np.sin(dt)**2, 2*dt + np.sin(2*dt)]])
    return phi, Q


def constant_velocity(g, dt):
    # phi = [[1, t], [0, 1]], phi(s)G = g[s, 1]'
    # Q = g^2 [[t^3/3, t^2/2], [t^2/2, t]]
    phi = np.array([[1.0, dt], [0.0, 1.0]])
    Q = g**2 * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
    return phi, Q


def scalar_system(a, g, dt):
    # x' = a x + g u
    # phi = exp(a t); Q = g^2 (exp(2 a t) - 1) / (2 a)
    phi = np.array([[np.exp(a*dt)]])
    Q = np.array([[g**2 * np.expm1(2*a*dt) / (2*a)]])
    return phi, Q


F_CV = np.array([[0.0, 1.0], [0.0, 0.0]])
F_OSC = np.array([[0.0, 1.0], [-1.0, 0.0]])
G_OSC = np.array([[0.0], [2.0]])


def test_documented_oscillator_example():
    phi, Q = van_loan_discretization(F_OSC, G_OSC, 0.1)
    # cos 0.1 = 0.99500417, sin 0.1 = 0.09983342
    # Q11 = 0.2 - sin 0.2 = 0.00133067
    # Q12 = 2 sin^2 0.1 = 0.01993342
    # Q22 = 0.2 + sin 0.2 = 0.39866933
    exp_phi, exp_Q = oscillator(0.1)
    check(phi, exp_phi)
    check(Q, exp_Q)


def test_oscillator_longer_step():
    phi, Q = van_loan_discretization(F_OSC, G_OSC, 2.0)
    exp_phi, exp_Q = oscillator(2.0)  # closed form above at t = 2
    check(phi, exp_phi)
    check(Q, exp_Q)


def test_constant_velocity_model():
    G = np.array([[0.0], [3.0]])
    phi, Q = van_loan_discretization(F_CV, G, 0.5)
    # phi = [[1, 0.5], [0, 1]]
    # Q = 9 * [[0.125/3, 0.25/2], [0.25/2, 0.5]] = [[0.375, 1.125], [1.125, 4.5]]
    np.testing.assert_allclose(phi, [[1.0, 0.5], [0.0, 1.0]], rtol=1e-6, atol=1e-12)
    check(Q, [[0.375, 1.125], [1.125, 4.5]])


def test_scalar_stable_system():
    phi, Q = van_loan_discretization(np.array([[-2.0]]), np.array([[3.0]]), 0.7)
    # phi = exp(-1.4); Q = 9 (1 - exp(-2.8)) / 4
    check(phi, [[np.exp(-1.4)]])
    check(Q, [[9 * (1 - np.exp(-2.8)) / 4]])


def test_scalar_unstable_system():
    phi, Q = van_loan_discretization(np.array([[1.5]]), np.array([[2.0]]), 1.0)
    # phi = exp(1.5); Q = 4 (exp(3) - 1) / 3
    check(phi, [[np.exp(1.5)]])
    check(Q, [[4 * (np.exp(3.0) - 1) / 3]])


def test_two_independent_noise_inputs():
    F = np.diag([-1.0, -3.0])
    G = np.array([[1.0, 2.0], [3.0, 4.0]])
    dt = 0.4
    phi, Q = van_loan_discretization(F, G, dt)
    # GG' = [[1+4, 3+8], [3+8, 9+16]] = [[5, 11], [11, 25]]
    # Q_ij = (GG')_ij (1 - exp(-(a_i+a_j) t)) / (a_i+a_j), a = [1, 3]
    exp_Q = [[5 * (1 - np.exp(-0.8)) / 2, 11 * (1 - np.exp(-1.6)) / 4],
             [11 * (1 - np.exp(-1.6)) / 4, 25 * (1 - np.exp(-2.4)) / 6]]
    np.testing.assert_allclose(phi, np.diag([np.exp(-0.4), np.exp(-1.2)]),
                               rtol=1e-6, atol=1e-12)
    check(Q, exp_Q)


@pytest.mark.parametrize("g", [1e-6, 1e6])
def test_scalar_scaled_noise_gain(g):
    phi, Q = van_loan_discretization(np.array([[-1.0]]), np.array([[g]]), 1.0)
    # phi = exp(-1); Q = g^2 (1 - exp(-2)) / 2, about 4.3e-13 or 4.3e11
    check(phi, [[np.exp(-1.0)]])
    check(Q, [[g**2 * (1 - np.exp(-2.0)) / 2]])


@pytest.mark.parametrize("g", [1e-6, 1e6])
def test_constant_velocity_scaled_noise_gain(g):
    phi, Q = van_loan_discretization(F_CV, np.array([[0.0], [g]]), 1.0)
    # Q = g^2 [[1/3, 1/2], [1/2, 1]]
    exp_phi, exp_Q = constant_velocity(g, 1.0)
    np.testing.assert_allclose(phi, exp_phi, rtol=1e-6, atol=1e-12)
    check(Q, exp_Q)


def test_very_small_time_step():
    phi, Q = van_loan_discretization(np.array([[-2.0]]), np.array([[3.0]]), 1e-12)
    # phi = exp(-2e-12); Q = 9 (1 - exp(-4e-12)) / 4, about 9e-12
    exp_phi, exp_Q = scalar_system(-2.0, 3.0, 1e-12)
    check(phi, exp_phi)
    check(Q, exp_Q)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scalar_change_of_time_units(scale):
    a = -1.0 / scale
    phi, Q = van_loan_discretization(np.array([[a]]), np.array([[1.0]]), scale)
    # a*dt = -1: phi = exp(-1); Q = scale (1 - exp(-2)) / 2
    check(phi, [[np.exp(-1.0)]])
    check(Q, [[scale * (1 - np.exp(-2.0)) / 2]])


def test_second_call_with_new_time_step():
    van_loan_discretization(F_OSC, G_OSC, 0.1)
    phi, Q = van_loan_discretization(F_OSC, G_OSC, 0.3)
    exp_phi, exp_Q = oscillator(0.3)  # closed form above at t = 0.3
    check(phi, exp_phi)
    check(Q, exp_Q)


def test_second_call_after_changing_G_in_place():
    F = F_CV.copy()
    G = np.array([[0.0], [1.0]])
    van_loan_discretization(F, G, 0.5)
    G[1, 0] = 2.0
    phi, Q = van_loan_discretization(F, G, 0.5)
    # Q = 4 [[0.125/3, 0.125], [0.125, 0.5]]
    np.testing.assert_allclose(phi, [[1.0, 0.5], [0.0, 1.0]], rtol=1e-6, atol=1e-12)
    check(Q, [[0.5/3, 0.5], [0.5, 2.0]])


def test_second_call_after_changing_F_in_place():
    F = np.array([[-1.0]])
    G = np.array([[1.0]])
    van_loan_discretization(F, G, 1.0)
    F[0, 0] = -2.0
    phi, Q = van_loan_discretization(F, G, 1.0)
    # phi = exp(-2); Q = (1 - exp(-4)) / 4
    check(phi, [[np.exp(-2.0)]])
    check(Q, [[(1 - np.exp(-4.0)) / 4]])


# LOOKS WRONG: the description says the function returns "the sigma and Q_k", I would expect "phi (the state transition matrix) and Q_k", because the example returns phi and sigma usually denotes a covariance or standard deviation.
