import numpy as np
import pytest
import control as ct
from control.freqplot import gangof4_response


def first_order_expected(omega):
    # P = 1/(s+1), C = 2, so 1 + PC = (s+3)/(s+1)
    s = 1j * np.asarray(omega)
    return np.array([
        [2 / (s + 3), 1 / (s + 3)],                  # T, PS
        [2 * (s + 1) / (s + 3), (s + 1) / (s + 3)],  # CS, S
    ])


def test_returns_frequency_response_data_with_2x2_shape():
    omega = np.array([0.1, 1.0, 3.0, 10.0])
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), omega)
    assert isinstance(response, ct.FrequencyResponseData)
    assert response.ninputs == 2
    assert response.noutputs == 2
    assert response.frdata.shape == (2, 2, 4)  # outputs, inputs, frequencies


def test_signal_labels():
    response = gangof4_response(
        ct.tf([1], [1, 1]), ct.tf([2], [1]), np.array([0.1, 1.0, 10.0]))
    assert list(response.input_labels) == ['r', 'd']
    assert list(response.output_labels) == ['y', 'u']


def test_explicit_frequencies_are_used():
    omega = np.array([0.2, 0.7, 1.5, 8.0])
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), omega)
    np.testing.assert_allclose(response.omega, omega)


def test_first_order_plant_proportional_controller_values():
    omega = np.array([1.0, 3.0, 10.0])
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), omega)
    H = response.frdata

    # At w=1: 1/(3+j) = (3-j)/10
    np.testing.assert_allclose(H[0, 0, 0], 0.6 - 0.2j)  # T = 2(3-j)/10
    np.testing.assert_allclose(H[0, 1, 0], 0.3 - 0.1j)  # PS = (3-j)/10
    np.testing.assert_allclose(H[1, 0, 0], 0.8 + 0.4j)  # CS = 2(1+j)(3-j)/10
    np.testing.assert_allclose(H[1, 1, 0], 0.4 + 0.2j)  # S = (1+j)(3-j)/10

    # At w=3: 1/(3+3j) = (1-j)/6
    np.testing.assert_allclose(H[0, 0, 1], (1 - 1j) / 3)  # T = 2(1-j)/6
    np.testing.assert_allclose(H[0, 1, 1], (1 - 1j) / 6)  # PS = (1-j)/6
    np.testing.assert_allclose(H[1, 0, 1], (4 + 2j) / 3)  # CS = 2(1+3j)(1-j)/6
    np.testing.assert_allclose(H[1, 1, 1], (2 + 1j) / 3)  # S = (1+3j)(1-j)/6


def test_dynamic_controller_values():
    P = ct.tf([1], [1, 0])     # 1/s
    C = ct.tf([1, 2], [1, 0])  # (s+2)/s
    response = gangof4_response(P, C, np.array([0.5, 1.0, 2.0]))
    H = response.frdata

    # At w=1: P = -j, C = 1-2j, 1+PC = -1-j, S = (-1+j)/2
    np.testing.assert_allclose(H[0, 0, 1], 1.5 - 0.5j)   # T = 1 - S
    np.testing.assert_allclose(H[0, 1, 1], 0.5 + 0.5j)   # PS = -j(-1+j)/2
    np.testing.assert_allclose(H[1, 0, 1], 0.5 + 1.5j)   # CS = (1-2j)(-1+j)/2
    np.testing.assert_allclose(H[1, 1, 1], -0.5 + 0.5j)  # S


def test_state_space_inputs():
    P = ct.ss([[-1.0]], [[1.0]], [[1.0]], [[0.0]])  # 1/(s+1)
    C = ct.ss([], [], [], [[2.0]])                  # 2
    omega = np.array([0.1, 1.0, 5.0, 20.0])
    response = gangof4_response(P, C, omega)
    # T = 2/(s+3), PS = 1/(s+3), CS = 2(s+1)/(s+3), S = (s+1)/(s+3)
    np.testing.assert_allclose(response.frdata, first_order_expected(omega))


def test_gang_of_four_identities():
    P = ct.tf([1, 3], [1, 2, 5])
    C = ct.tf([4, 1], [1, 10])
    omega = np.logspace(-2, 2, 25)
    H = gangof4_response(P, C, omega).frdata
    p = P(1j * omega)
    c = C(1j * omega)
    np.testing.assert_allclose(H[0, 0] + H[1, 1], np.ones(25))  # T + S = 1
    np.testing.assert_allclose(H[1, 1], 1 / (1 + p * c))        # S = 1/(1+PC)
    np.testing.assert_allclose(H[0, 1], p * H[1, 1])            # PS = P*S
    np.testing.assert_allclose(H[1, 0], c * H[1, 1])            # CS = C*S


def test_automatic_frequencies_give_correct_values():
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]))
    assert len(response.omega) > 2
    # T = 2/(s+3), PS = 1/(s+3), CS = 2(s+1)/(s+3), S = (s+1)/(s+3)
    np.testing.assert_allclose(
        response.frdata, first_order_expected(response.omega))


@pytest.mark.parametrize("Hz, unit", [
    (False, 1.0),      # decades in rad/s
    (True, 2 * np.pi)  # 1 Hz = 2*pi rad/s
])
def test_automatic_limits_are_full_decades(Hz, unit):
    response = gangof4_response(ct.tf([1], [1, 1]), ct.tf([2], [1]), Hz=Hz)
    exponents = np.log10(
        np.array([response.omega.min(), response.omega.max()]) / unit)
    np.testing.assert_allclose(exponents, np.round(exponents), atol=1e-8)


def test_hz_does_not_change_explicit_frequencies():
    omega = np.array([0.1, 1.0, 10.0])
    response = gangof4_response(
        ct.tf([1], [1, 1]), ct.tf([2], [1]), omega, Hz=True)
    np.testing.assert_allclose(response.omega, omega)  # still rad/s
    np.testing.assert_allclose(response.frdata, first_order_expected(omega))


# LOOKS WRONG: omega_limits and omega_num are "Ignored if data is not a list of systems", I would expect them to apply to P and C, because there is no `data` argument and as written they could be ignored on every call.
