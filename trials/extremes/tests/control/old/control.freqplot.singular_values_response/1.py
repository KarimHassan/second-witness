import numpy as np
import pytest

import control as ct
from control.freqplot import singular_values_response


def static_system(D):
    return ct.ss([], [], [], D)


def values_at_each_frequency(response):
    """Return singular values as (nsv, nfreq), sorted so order is not assumed."""
    data = np.asarray(response.frdata)
    assert data.ndim == 3
    assert data.shape[1] == 1
    assert np.allclose(np.imag(data), 0)
    return np.sort(np.real(data[:, 0, :]), axis=0)


def test_returns_frequency_response_data_at_given_frequencies():
    omega = np.array([0.1, 1.0, 10.0])
    response = singular_values_response(ct.tf([1], [1, 1]), omega=omega)
    assert isinstance(response, ct.FrequencyResponseData)
    assert response.ninputs == 1
    assert response.noutputs == 1
    np.testing.assert_allclose(response.omega, omega)


def test_siso_first_order_lag():
    omega = np.array([0.1, 1.0, 10.0])
    response = singular_values_response(ct.tf([1], [1, 1]), omega=omega)
    # |1/(jw + 1)| = 1/sqrt(1 + w^2)
    expected = np.array([[
        1 / np.sqrt(1.01),  # w = 0.1
        1 / np.sqrt(2),     # w = 1
        1 / np.sqrt(101),   # w = 10
    ]])
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


def test_static_coupled_matrix():
    omega = np.array([0.5, 2.0, 8.0])
    response = singular_values_response(
        static_system([[3, 0], [4, 5]]), omega=omega)
    # D^T D = [[25, 20], [20, 25]], eigenvalues 25 -/+ 20 = 5, 45
    expected = np.tile([[np.sqrt(5)], [np.sqrt(45)]], (1, 3))
    assert response.noutputs == 2
    assert response.ninputs == 1
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


def test_dynamic_diagonal_system():
    system = ct.tf([[[1], [0]], [[0], [2]]],
                   [[[1, 1], [1]], [[1], [1, 2]]])
    omega = np.array([1.0, 2.0])
    response = singular_values_response(system, omega=omega)
    # channel 1: 1/sqrt(1 + w^2); channel 2: 2/sqrt(4 + w^2)
    # w = 1: 1/sqrt(2), 2/sqrt(5)
    # w = 2: 1/sqrt(5), 2/sqrt(8)
    expected = np.array([
        [1 / np.sqrt(2), 1 / np.sqrt(5)],
        [2 / np.sqrt(5), 2 / np.sqrt(8)],
    ])
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


def test_documentation_example():
    omega = np.logspace(-4, 1, 1000)
    den = [75, 1]
    G = ct.tf([[[87.8], [-86.4]], [[108.2], [-109.6]]],
              [[den, den], [den, den]])
    response = singular_values_response(G, omega=omega)
    # G(jw) = K / (75 jw + 1), so sv(G) = sv(K) / sqrt(1 + (75 w)^2)
    # sum of sv^2 = 87.8^2 + 86.4^2 + 108.2^2 + 109.6^2
    #             = 7708.84 + 7464.96 + 11707.24 + 12012.16 = 38893.2
    # product of sv = |87.8*(-109.6) - (-86.4)*108.2|
    #               = |-9622.88 + 9348.48| = 274.4
    total, product = 38893.2, 274.4
    root = np.sqrt(total**2 - 4 * product**2)
    sv_K = np.sqrt([(total - root) / 2, (total + root) / 2])
    expected = sv_K[:, None] / np.sqrt(1 + (75 * omega)**2)
    assert response.noutputs == 2
    assert response.ninputs == 1
    np.testing.assert_allclose(response.omega, omega)
    np.testing.assert_allclose(
        values_at_each_frequency(response), expected, rtol=1e-6)


@pytest.mark.parametrize("D, expected", [
    # D D^T = diag(9, 16)
    ([[3, 0, 0], [0, 4, 0]], [3, 4]),
    # D^T D = diag(9, 16)
    ([[3, 0], [0, 4], [0, 0]], [3, 4]),
    # column vector: sqrt(9 + 16) = 5
    ([[3], [4]], [5]),
    # row vector: sqrt(9 + 16) = 5
    ([[3, 4]], [5]),
])
def test_non_square_number_of_singular_values(D, expected):
    omega = np.array([1.0, 3.0])
    response = singular_values_response(static_system(D), omega=omega)
    assert response.noutputs == len(expected)
    assert response.ninputs == 1
    np.testing.assert_allclose(
        values_at_each_frequency(response),
        np.tile(np.array(expected)[:, None], (1, 2)))


def test_discrete_time_system():
    omega = np.array([0.5, 1.0, 2.0])
    response = singular_values_response(
        ct.tf([1], [1, -0.5], 1), omega=omega)
    # |e^{jw} - 0.5|^2 = 1 - cos(w) + 0.25 = 1.25 - cos(w)
    expected = (1 / np.sqrt(1.25 - np.cos(omega)))[None, :]
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


def test_omega_limits_in_rad_per_sec():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.2, 30], omega_num=25)
    assert len(response.omega) == 25
    # limits are already in rad/s
    np.testing.assert_allclose(np.min(response.omega), 0.2)
    np.testing.assert_allclose(np.max(response.omega), 30)
    expected = (1 / np.sqrt(1 + response.omega**2))[None, :]
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


def test_omega_limits_in_hz():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[1, 10], omega_num=20, Hz=True)
    assert len(response.omega) == 20
    # 1 Hz = 2 pi rad/s; 10 Hz = 20 pi rad/s
    np.testing.assert_allclose(np.min(response.omega), 2 * np.pi)
    np.testing.assert_allclose(np.max(response.omega), 20 * np.pi)
    expected = (1 / np.sqrt(1 + response.omega**2))[None, :]
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


def test_two_element_omega_list_acts_as_limits():
    system = ct.tf([1], [1, 1])
    from_omega = singular_values_response(
        system, omega=[0.2, 30], omega_num=15)
    from_limits = singular_values_response(
        system, omega_limits=[0.2, 30], omega_num=15)
    assert len(from_omega.omega) == 15
    np.testing.assert_allclose(from_omega.omega, from_limits.omega)
    np.testing.assert_allclose(
        values_at_each_frequency(from_omega),
        values_at_each_frequency(from_limits))


def test_default_number_of_samples(monkeypatch):
    monkeypatch.setitem(
        ct.config.defaults, 'freqplot.number_of_samples', 37)
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.1, 10])
    assert len(response.omega) == 37


@pytest.mark.parametrize("Hz, unit", [
    (False, 1.0),       # decades in rad/s
    (True, 2 * np.pi),  # decades in Hz: f = w / (2 pi)
])
def test_automatic_limits_are_full_decades(Hz, unit):
    response = singular_values_response(ct.tf([1], [1, 1]), Hz=Hz)
    exponents = np.log10(
        [np.min(response.omega) / unit, np.max(response.omega) / unit])
    np.testing.assert_allclose(exponents, np.round(exponents), atol=1e-9)


def test_hz_does_not_rescale_explicit_frequencies():
    omega = np.array([0.1, 1.0, 10.0])
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega=omega, Hz=True)
    # omega is documented in rad/s, so it is used as given
    np.testing.assert_allclose(response.omega, omega)
    expected = (1 / np.sqrt(1 + omega**2))[None, :]
    np.testing.assert_allclose(values_at_each_frequency(response), expected)


# LOOKS WRONG: `sysdata` may be a list of systems but the return type is only `FrequencyResponseData`, I would expect a list of responses to be documented for list input, since one such object is described as holding one system's singular values.
# LOOKS WRONG: a two-element `omega` is said to equal `omega_limits` (in Hz if Hz=True) while `omega` is said to be in rad/sec, I would expect one stated unit for this case, since the two statements conflict when Hz=True.

# NOT SETTLED: the order of the singular values along the outputs is not stated (these tests sort them), is output 0 always the largest singular value?
