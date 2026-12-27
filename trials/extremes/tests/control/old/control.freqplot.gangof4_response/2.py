import numpy as np
import pytest

import control as ct
from control.freqplot import gangof4_response


def first_order():
    # P = 1/(s+1), C = 2, so 1 + PC = (s+3)/(s+1)
    return ct.tf([1], [1, 1]), ct.tf([2], [1])


def test_returns_frequency_response_data():
    P, C = first_order()
    resp = gangof4_response(P, C, omega=np.array([1.0, 2.0, 3.0]))
    assert isinstance(resp, ct.FrequencyResponseData)


def test_signal_labels_and_shape():
    P, C = first_order()
    resp = gangof4_response(P, C, omega=np.array([1.0, 2.0, 3.0]))
    assert list(resp.input_labels) == ['r', 'd']
    assert list(resp.output_labels) == ['y', 'u']
    # 2 outputs x 2 inputs x 3 frequencies
    assert resp.complex.shape == (2, 2, 3)


def test_explicit_omega_is_used():
    P, C = first_order()
    omega = np.array([0.5, 1.0, 7.0])
    resp = gangof4_response(P, C, omega=omega)
    np.testing.assert_allclose(resp.omega, omega)


def test_first_order_values():
    P, C = first_order()
    resp = gangof4_response(P, C, omega=np.array([1.0, 2.0, 3.0]))
    H = resp.complex

    # s = j: 1/(s+3) = (3-j)/10
    expected_1 = np.array([
        [0.6 - 0.2j,   # T  = 2/(s+3) = 2(3-j)/10
         0.3 - 0.1j],  # PS = 1/(s+3) = (3-j)/10
        [0.8 + 0.4j,   # CS = 2(s+1)/(s+3) = 2(0.4+0.2j)
         0.4 + 0.2j],  # S  = (s+1)/(s+3) = (1+j)(3-j)/10
    ])
    # s = 3j: 1/(s+3) = (1-j)/6
    expected_3 = np.array([
        [(1 - 1j) / 3,   # T  = 2(1-j)/6
         (1 - 1j) / 6],  # PS = (1-j)/6
        [(4 + 2j) / 3,   # CS = 2(2+j)/3
         (2 + 1j) / 3],  # S  = (1+3j)(1-j)/6 = (4+2j)/6
    ])
    np.testing.assert_allclose(H[:, :, 0], expected_1, rtol=1e-10)
    np.testing.assert_allclose(H[:, :, 2], expected_3, rtol=1e-10)


def test_dynamic_controller_values():
    # P = 1/s, C = (s+1)/s, evaluated at s = j
    P = ct.tf([1], [1, 0])
    C = ct.tf([1, 1], [1, 0])
    resp = gangof4_response(P, C, omega=np.array([1.0, 2.0, 4.0]))

    # P = -j, C = 1-j, PC = -1-j, 1+PC = -j, S = 1/(-j) = j
    expected = np.array([
        [1 - 1j,   # T  = PC*S = (-1-j)j
         1 + 0j],  # PS = (-j)j
        [1 + 1j,   # CS = (1-j)j
         0 + 1j],  # S  = j
    ])
    np.testing.assert_allclose(resp.complex[:, :, 0], expected, atol=1e-10)


def test_state_space_inputs():
    # Same systems as first_order(), in state-space form
    P = ct.ss([[-1]], [[1]], [[1]], [[0]])
    C = ct.ss([], [], [], [[2]])
    resp = gangof4_response(P, C, omega=np.array([1.0, 2.0, 3.0]))
    expected = np.array([
        [0.6 - 0.2j, 0.3 - 0.1j],  # [T, PS] = [2, 1](3-j)/10
        [0.8 + 0.4j, 0.4 + 0.2j],  # [CS, S] = [2, 1](1+j)(3-j)/10
    ])
    np.testing.assert_allclose(resp.complex[:, :, 0], expected, rtol=1e-10)


def test_sensitivity_identities():
    P = ct.tf([3], [1, 2, 5])
    C = ct.tf([2, 1], [1, 10])
    omega = np.logspace(-2, 2, 25)
    H = gangof4_response(P, C, omega=omega).complex
    Pjw = 3 / ((1j * omega)**2 + 2 * (1j * omega) + 5)
    Cjw = (2j * omega + 1) / (1j * omega + 10)
    S = 1 / (1 + Pjw * Cjw)  # S = 1/(1+PC)
    np.testing.assert_allclose(H[0, 0], Pjw * Cjw * S, rtol=1e-9)  # T
    np.testing.assert_allclose(H[0, 1], Pjw * S, rtol=1e-9)        # PS
    np.testing.assert_allclose(H[1, 0], Cjw * S, rtol=1e-9)        # CS
    np.testing.assert_allclose(H[1, 1], S, rtol=1e-9)              # S
    np.testing.assert_allclose(H[0, 0] + H[1, 1], 1, rtol=1e-9)    # T+S=1


def test_omega_limits_and_num():
    P, C = first_order()
    resp = gangof4_response(P, C, omega_limits=[0.2, 50], omega_num=17)
    assert len(resp.omega) == 17
    assert resp.omega[0] == pytest.approx(0.2)   # lower limit, rad/s
    assert resp.omega[-1] == pytest.approx(50)   # upper limit, rad/s


def test_two_element_omega_list_equals_omega_limits():
    P, C = first_order()
    a = gangof4_response(P, C, omega=[0.2, 50], omega_num=11)
    b = gangof4_response(P, C, omega_limits=[0.2, 50], omega_num=11)
    np.testing.assert_allclose(a.omega, b.omega)
    np.testing.assert_allclose(a.complex, b.complex)


def test_default_number_of_samples():
    P, C = first_order()
    resp = gangof4_response(P, C, omega_limits=[0.1, 10])
    expected = ct.config.defaults['freqplot.number_of_samples']
    assert len(resp.omega) == expected


def test_omega_limits_in_hz():
    P, C = first_order()
    resp = gangof4_response(P, C, omega_limits=[1, 10], omega_num=9, Hz=True)
    assert resp.omega[0] == pytest.approx(2 * np.pi)    # 1 Hz * 2 pi
    assert resp.omega[-1] == pytest.approx(20 * np.pi)  # 10 Hz * 2 pi


def test_automatic_limits_are_full_decades_in_hz():
    P, C = first_order()
    resp = gangof4_response(P, C, Hz=True)
    # endpoints in Hz = omega / (2 pi), each an integer power of 10
    exponents = np.log10(resp.omega[[0, -1]] / (2 * np.pi))
    np.testing.assert_allclose(exponents, np.round(exponents), atol=1e-9)


# LOOKS WRONG: omega_limits and omega_num are "Ignored if data is not a list of systems", but there is no `data` argument (only P and C); I would expect them to apply here, so the sentence seems copied from a plotting function.

# NOT SETTLED: only a two-element "list" is said to mean limits; should a two-element tuple or NumPy array passed as `omega` be treated as bounds or as two frequencies?
