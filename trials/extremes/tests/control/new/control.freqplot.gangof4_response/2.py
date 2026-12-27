import numpy as np
import pytest
import control as ct
from control.freqplot import gangof4_response

TWO_PI = 2 * np.pi


def first_order(gain, pole=1.0):
    return ct.tf([gain], [1, pole])


def gain_only(gain):
    return ct.tf([gain], [1])


def check(response, omega, T, PS, CS, S, rtol=1e-6):
    np.testing.assert_allclose(response.omega, omega, rtol=1e-12)
    got = np.asarray(response.frdata)
    assert got.shape == (2, 2, len(omega))
    np.testing.assert_allclose(got[0, 0], T, rtol=rtol)   # r -> y
    np.testing.assert_allclose(got[0, 1], PS, rtol=rtol)  # d -> y
    np.testing.assert_allclose(got[1, 0], CS, rtol=rtol)  # r -> u
    np.testing.assert_allclose(got[1, 1], S, rtol=rtol)   # d -> u


# P = 1/(s+1), C = 2, so 1 + PC = (s+3)/(s+1)
OMEGA = np.array([1.0, 2.0, 3.0])
# T = 2/(s+3): 2/(3+j) = 0.6-0.2j; 2/(3+2j) = (6-4j)/13; 2/(3+3j) = (1-j)/3
T_BASE = np.array([0.6 - 0.2j, (6 - 4j) / 13, (1 - 1j) / 3])
# PS = 1/(s+3) = T/2
PS_BASE = np.array([0.3 - 0.1j, (3 - 2j) / 13, (1 - 1j) / 6])
# CS = 2(s+1)/(s+3) = 2*S
CS_BASE = np.array([0.8 + 0.4j, (14 + 8j) / 13, (4 + 2j) / 3])
# S = (s+1)/(s+3) = 1-T: 0.4+0.2j; (7+4j)/13; (2+j)/3
S_BASE = np.array([0.4 + 0.2j, (7 + 4j) / 13, (2 + 1j) / 3])


def test_static_controller_values():
    response = gangof4_response(first_order(1), gain_only(2), omega=OMEGA)
    check(response, OMEGA, T_BASE, PS_BASE, CS_BASE, S_BASE)


def test_returns_frequency_response_data_with_labels():
    response = gangof4_response(first_order(1), gain_only(2), omega=OMEGA)
    assert isinstance(response, ct.FrequencyResponseData)
    assert list(response.input_labels) == ['r', 'd']
    assert list(response.output_labels) == ['y', 'u']


def test_dynamic_controller_values():
    # P = 1/(s+1), C = (s+1)/s, PC = 1/s
    omega = np.array([0.5, 1.0, 2.0])
    s = 1j * omega
    response = gangof4_response(
        first_order(1), ct.tf([1, 1], [1, 0]), omega=omega)
    check(response, omega,
          T=1 / (s + 1),            # (1/s)/(1+1/s)
          PS=s / (s + 1) ** 2,      # P*S = 1/(s+1) * s/(s+1)
          CS=np.ones(3),            # (s+1)/s * s/(s+1) = 1
          S=s / (s + 1))            # 1/(1+1/s)


def test_state_space_process():
    response = gangof4_response(
        ct.ss([[-1]], [[1]], [[1]], [[0]]), gain_only(2), omega=OMEGA)
    check(response, OMEGA, T_BASE, PS_BASE, CS_BASE, S_BASE)


@pytest.mark.parametrize("k", [1e-12, 1e12])
def test_change_of_units_of_process_output(k):
    # P -> k*P and C -> C/k leaves PC unchanged:
    # T and S are unchanged, PS is multiplied by k, CS is divided by k
    response = gangof4_response(
        first_order(k), gain_only(2 / k), omega=OMEGA)
    check(response, OMEGA, T_BASE, k * PS_BASE, CS_BASE / k, S_BASE)


def test_very_small_loop_gain():
    # P = 1e-12/(s+1), C = 2, 1 + PC = (s+1+2e-12)/(s+1)
    s = 1j * OMEGA
    den = s + 1 + 2e-12
    response = gangof4_response(first_order(1e-12), gain_only(2), omega=OMEGA)
    check(response, OMEGA,
          T=2e-12 / den,            # PC/(1+PC)
          PS=1e-12 / den,           # P/(1+PC)
          CS=2 * (s + 1) / den,     # C/(1+PC)
          S=(s + 1) / den)          # 1/(1+PC)


def test_very_large_loop_gain():
    # P = 1e12/(s+1), C = 2, 1 + PC = (s+1+2e12)/(s+1)
    s = 1j * OMEGA
    den = s + 1 + 2e12
    response = gangof4_response(first_order(1e12), gain_only(2), omega=OMEGA)
    check(response, OMEGA,
          T=2e12 / den,             # PC/(1+PC)
          PS=1e12 / den,            # P/(1+PC)
          CS=2 * (s + 1) / den,     # C/(1+PC)
          S=(s + 1) / den)          # 1/(1+PC), about 5e-13


@pytest.mark.parametrize("w0", [1e-10, 1e10])
def test_change_of_time_units(w0):
    # P = w0/(s+w0) evaluated at w0*OMEGA equals 1/(s+1) at OMEGA
    omega = w0 * OMEGA
    response = gangof4_response(
        first_order(w0, w0), gain_only(2), omega=omega)
    check(response, omega, T_BASE, PS_BASE, CS_BASE, S_BASE)


def test_second_call_with_changed_controller():
    P = first_order(1)
    gangof4_response(P, gain_only(2), omega=OMEGA)
    response = gangof4_response(P, gain_only(4), omega=OMEGA)
    s = 1j * OMEGA
    # 1 + PC = (s+5)/(s+1)
    check(response, OMEGA,
          T=4 / (s + 5),
          PS=1 / (s + 5),
          CS=4 * (s + 1) / (s + 5),
          S=(s + 1) / (s + 5))


def test_second_call_with_changed_frequencies():
    P, C = first_order(1), gain_only(2)
    gangof4_response(P, C, omega=OMEGA)
    omega = np.array([4.0, 5.0, 6.0])
    s = 1j * omega
    response = gangof4_response(P, C, omega=omega)
    # 1 + PC = (s+3)/(s+1)
    check(response, omega,
          T=2 / (s + 3),
          PS=1 / (s + 3),
          CS=2 * (s + 1) / (s + 3),
          S=(s + 1) / (s + 3))


def test_omega_limits_in_rad_per_sec():
    response = gangof4_response(
        first_order(1), gain_only(2), omega_limits=[0.02, 50])
    np.testing.assert_allclose(
        [response.omega[0], response.omega[-1]], [0.02, 50], rtol=1e-10)
    s = 1j * response.omega
    np.testing.assert_allclose(
        response.frdata[0, 0], 2 / (s + 3), rtol=1e-6)  # T = 2/(s+3)


def test_omega_limits_in_hz_after_rad_per_sec():
    P, C = first_order(1), gain_only(2)
    gangof4_response(P, C, omega_limits=[0.02, 50])
    response = gangof4_response(P, C, omega_limits=[0.02, 50], Hz=True)
    # limits in Hz -> rad/s: 2*pi*0.02 and 2*pi*50
    np.testing.assert_allclose(
        [response.omega[0], response.omega[-1]],
        [TWO_PI * 0.02, TWO_PI * 50], rtol=1e-10)
    s = 1j * response.omega
    np.testing.assert_allclose(
        response.frdata[1, 1], (s + 1) / (s + 3), rtol=1e-6)  # S


def test_two_element_omega_list_equals_omega_limits():
    P, C = first_order(1), gain_only(2)
    a = gangof4_response(P, C, omega=[0.02, 50])
    b = gangof4_response(P, C, omega_limits=[0.02, 50])
    np.testing.assert_allclose(a.omega, b.omega, rtol=1e-12)
    np.testing.assert_allclose(a.frdata, b.frdata, rtol=1e-10)


@pytest.mark.parametrize("Hz, unit", [(False, 1.0), (True, TWO_PI)])
def test_automatic_limits_are_full_decades(Hz, unit):
    response = gangof4_response(first_order(1), gain_only(2), Hz=Hz)
    # limits in the chosen unit are 10**n for integer n
    exponents = np.log10(
        np.array([response.omega[0], response.omega[-1]]) / unit)
    np.testing.assert_allclose(exponents, np.round(exponents), rtol=0,
                               atol=1e-9)

# LOOKS WRONG: omega_limits and omega_num are "Ignored if data is not a list of systems", I would expect them to apply to P and C, because this function has no `data` argument and the clause appears copied from another function (omega_num is therefore not tested).
