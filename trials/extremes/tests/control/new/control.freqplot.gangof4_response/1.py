import numpy as np
import pytest
import control as ct
from control.freqplot import gangof4_response

OMEGA = np.array([0.1, 1.0, 3.0, 10.0])


def check(response, omega, T, PS, CS, S):
    np.testing.assert_allclose(response.omega, omega, rtol=1e-12)
    got = np.asarray(response.complex)
    assert got.shape == (2, 2, len(omega))
    expected = [[T, PS], [CS, S]]
    for i in range(2):
        for j in range(2):
            np.testing.assert_allclose(
                got[i, j], expected[i][j] * np.ones(len(omega)), rtol=1e-6,
                err_msg=f"entry [{i}, {j}]")


def first_order_expected(k, omega):
    # P = 1/(s+1), C = k, so 1 + PC = (s+1+k)/(s+1)
    s = 1j * omega
    T = k / (s + 1 + k)          # PC/(1+PC) = k/(s+1+k)
    PS = 1 / (s + 1 + k)         # P/(1+PC) = 1/(s+1+k)
    CS = k * (s + 1) / (s + 1 + k)  # C/(1+PC) = k(s+1)/(s+1+k)
    S = (s + 1) / (s + 1 + k)    # 1/(1+PC) = (s+1)/(s+1+k)
    return T, PS, CS, S


def test_returns_frequency_response_data_with_labels():
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), OMEGA)
    assert isinstance(response, ct.FrequencyResponseData)
    assert list(response.input_labels) == ['r', 'd']
    assert list(response.output_labels) == ['y', 'u']


def test_first_order_plant_proportional_controller():
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), OMEGA)
    check(response, OMEGA, *first_order_expected(2, OMEGA))


def test_pi_controller():
    P = ct.tf([1], [1, 1])
    C = ct.tf([1, 2], [1, 0])
    s = 1j * OMEGA
    den = s**2 + 2 * s + 2  # s(s+1) + (s+2)
    response = gangof4_response(P, C, OMEGA)
    check(response, OMEGA,
          (s + 2) / den,            # T = PC/(1+PC)
          s / den,                  # PS = P/(1+PC)
          (s + 2) * (s + 1) / den,  # CS = C/(1+PC)
          s * (s + 1) / den)        # S = 1/(1+PC)


def test_state_space_inputs():
    P = ct.ss([[-1]], [[1]], [[1]], [[0]])  # 1/(s+1)
    C = ct.ss([], [], [], [[2]])            # 2
    response = gangof4_response(P, C, OMEGA)
    check(response, OMEGA, *first_order_expected(2, OMEGA))


def test_very_small_plant_gain():
    response = gangof4_response(ct.tf([1e-12], [1]), ct.tf([1], [1]), OMEGA)
    d = 1 + 1e-12  # 1 + PC
    check(response, OMEGA,
          1e-12 / d,  # T
          1e-12 / d,  # PS
          1 / d,      # CS
          1 / d)      # S


def test_very_large_plant_gain():
    response = gangof4_response(ct.tf([1e12], [1]), ct.tf([1], [1]), OMEGA)
    d = 1 + 1e12  # 1 + PC
    check(response, OMEGA,
          1e12 / d,  # T
          1e12 / d,  # PS
          1 / d,     # CS
          1 / d)     # S


def test_very_large_controller_gain():
    response = gangof4_response(ct.tf([1], [1]), ct.tf([1e12], [1]), OMEGA)
    d = 1 + 1e12  # 1 + PC
    check(response, OMEGA,
          1e12 / d,  # T
          1 / d,     # PS
          1e12 / d,  # CS
          1 / d)     # S


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_extreme_frequencies_with_integrator(scale):
    omega = scale * np.array([1.0, 2.0, 4.0])
    s = 1j * omega
    response = gangof4_response(ct.tf([1], [1]), ct.tf([1], [1, 0]), omega)
    check(response, omega,
          1 / (s + 1),        # T = (1/s)/(1+1/s)
          s / (s + 1),        # PS = 1/(1+1/s)
          1 / (s + 1),        # CS = (1/s)/(1+1/s)
          s / (s + 1))        # S = 1/(1+1/s)


def test_second_call_with_new_controller():
    P = ct.tf([1], [1, 1])
    first = gangof4_response(P, ct.tf([2], [1]), OMEGA)
    second = gangof4_response(P, ct.tf([5], [1]), OMEGA)
    check(second, OMEGA, *first_order_expected(5, OMEGA))
    check(first, OMEGA, *first_order_expected(2, OMEGA))


def test_second_call_with_new_frequencies():
    P = ct.tf([1], [1, 1])
    C = ct.tf([2], [1])
    gangof4_response(P, C, OMEGA)
    omega = np.array([0.5, 2.0, 7.0])
    response = gangof4_response(P, C, omega)
    check(response, omega, *first_order_expected(2, omega))


def test_two_element_omega_matches_omega_limits():
    P = ct.tf([1], [1, 1])
    C = ct.tf([2], [1])
    a = gangof4_response(P, C, omega=[0.1, 100.0])
    b = gangof4_response(P, C, omega_limits=[0.1, 100.0])
    np.testing.assert_allclose(a.omega, b.omega, rtol=1e-12)
    np.testing.assert_allclose(a.complex, b.complex, rtol=1e-12)
    # limits are bounds in rad/s: first sample 0.1, last sample 100
    np.testing.assert_allclose(a.omega[[0, -1]], [0.1, 100.0], rtol=1e-12)
    check(a, a.omega, *first_order_expected(2, a.omega))


def test_automatic_frequencies_values():
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]))
    check(response, response.omega, *first_order_expected(2, response.omega))


def test_hz_automatic_limits_are_full_decades_in_hz():
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), Hz=True)
    # limits in Hz = omega / (2 pi), each a power of ten
    exponents = np.log10(response.omega[[0, -1]] / (2 * np.pi))
    np.testing.assert_allclose(exponents, np.round(exponents), rtol=0, atol=1e-9)
    check(response, response.omega, *first_order_expected(2, response.omega))


def test_hz_does_not_change_units_of_explicit_omega():
    response = gangof4_response(
        ct.tf([1], [1, 1]), ct.tf([2], [1]), OMEGA, Hz=True)
    check(response, OMEGA, *first_order_expected(2, OMEGA))

# LOOKS WRONG: omega_limits and omega_num are "Ignored if data is not a list of systems", but I would expect them to apply to P and C, since there is no `data` argument and omega is said to be equivalent to omega_limits.
# LOOKS WRONG: the d-to-u entry is S with output named 'u', but for u as controller output and d a load disturbance it would be -T; S holds only if 'u' is the plant input including d, which should be stated.
