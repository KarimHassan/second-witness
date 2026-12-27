import numpy as np
import pytest

import control as ct
from control.freqplot import singular_values_response


def _values(response):
    """Singular values as (n_values, n_freq), sorted largest first at each frequency."""
    data = np.asarray(response.frdata)
    assert data.ndim == 3
    assert data.shape[1] == 1  # documented: a single input
    data = data[:, 0, :]
    np.testing.assert_array_equal(np.imag(data), 0)  # singular values are real
    data = np.real(data)
    assert np.all(data >= 0)
    return -np.sort(-data, axis=0)


def _static(D):
    return ct.ss([], [], [], D)


def test_returns_frequency_response_data_with_documented_dimensions():
    sys = _static([[1, 0], [0, 2], [0, 0]])  # 3 outputs, 2 inputs
    response = singular_values_response(sys, omega=[0.1, 1.0, 10.0])
    assert isinstance(response, ct.FrequencyResponseData)
    assert response.noutputs == 2  # min(3, 2) singular values
    assert response.ninputs == 1


def test_explicit_omega_is_used():
    omega = np.array([0.2, 0.7, 3.0, 11.0])
    response = singular_values_response(ct.tf([1], [1, 1]), omega=omega)
    np.testing.assert_allclose(response.omega, omega, rtol=1e-12)


def test_siso_first_order():
    omega = np.array([0.5, 1.0, 2.0])
    response = singular_values_response(ct.tf([1], [1, 1]), omega=omega)
    # |1/(1 + jw)| = 1/sqrt(1 + w^2): 1/sqrt(1.25), 1/sqrt(2), 1/sqrt(5)
    expected = [[1 / np.sqrt(1.25), 1 / np.sqrt(2), 1 / np.sqrt(5)]]
    np.testing.assert_allclose(_values(response), expected, rtol=1e-10)


def test_static_matrix():
    response = singular_values_response(
        _static([[3, 0], [4, 5]]), omega=[0.1, 1.0, 10.0])
    # D^T D = [[25, 20], [20, 25]], eigenvalues 45 and 5
    expected = np.array([[np.sqrt(45)] * 3, [np.sqrt(5)] * 3])
    np.testing.assert_allclose(_values(response), expected, rtol=1e-10)


def test_diagonal_mimo_state_space():
    sys = ct.ss([[-1, 0], [0, -10]], [[1, 0], [0, 1]],
                [[2, 0], [0, 30]], [[0, 0], [0, 0]])
    omega = np.array([0.1, 1.0, 100.0])
    response = singular_values_response(sys, omega=omega)
    # G = diag(2/(s+1), 30/(s+10)); singular values are the two magnitudes
    g1 = 2 / np.sqrt(1 + omega**2)
    g2 = 30 / np.sqrt(100 + omega**2)
    expected = np.array([np.maximum(g1, g2), np.minimum(g1, g2)])
    np.testing.assert_allclose(_values(response), expected, rtol=1e-10)


def test_documentation_example():
    den = [75, 1]
    G = ct.tf([[[87.8], [-86.4]], [[108.2], [-109.6]]],
              [[den, den], [den, den]])
    omega = np.array([1e-4, 1 / 75, 10.0])
    response = singular_values_response(G, omega=omega)
    # G = M/(75s + 1), M = [[87.8, -86.4], [108.2, -109.6]]
    # trace(M^T M) = 7708.84 + 7464.96 + 11707.24 + 12012.16 = 38893.2
    # |det M| = |87.8*(-109.6) + 86.4*108.2| = 274.4
    # s1^2 = (trace + sqrt(trace^2 - 4 det^2))/2, s2 = |det|/s1
    s1 = np.sqrt((38893.2 + np.sqrt(38893.2**2 - 4 * 274.4**2)) / 2)
    s2 = 274.4 / s1
    scale = 1 / np.sqrt(1 + (75 * omega)**2)
    np.testing.assert_allclose(
        _values(response), np.array([s1 * scale, s2 * scale]), rtol=1e-8)


@pytest.mark.parametrize("B", [[[3], [4]], [[3, 4]]])
def test_vector_transfer_has_one_singular_value(B):
    D = np.array(B)
    response = singular_values_response(_static(D), omega=[1.0, 2.0, 3.0])
    assert response.noutputs == 1
    # Euclidean norm of (3, 4) = 5
    np.testing.assert_allclose(_values(response), [[5, 5, 5]], rtol=1e-10)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scaled_static_matrix(scale):
    D = scale * np.array([[3.0, 0.0], [4.0, 5.0]])
    response = singular_values_response(_static(D), omega=[0.1, 1.0, 10.0])
    # singular values scale linearly: scale*sqrt(45), scale*sqrt(5)
    expected = scale * np.array([[np.sqrt(45)] * 3, [np.sqrt(5)] * 3])
    np.testing.assert_allclose(_values(response), expected, rtol=1e-8)


def test_very_small_result_at_very_high_frequency():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega=[1e11, 1e12, 1e13])
    # 1/sqrt(1 + w^2) = 1/w to double precision: 1e-11, 1e-12, 1e-13
    np.testing.assert_allclose(
        _values(response), [[1e-11, 1e-12, 1e-13]], rtol=1e-8)


def test_very_large_result_at_very_low_frequency():
    response = singular_values_response(
        ct.tf([1], [1, 0]), omega=[1e-12, 1e-11, 1e-10])
    # |1/(jw)| = 1/w: 1e12, 1e11, 1e10
    np.testing.assert_allclose(
        _values(response), [[1e12, 1e11, 1e10]], rtol=1e-8)


@pytest.mark.parametrize("a", [1e-12, 1e12])
def test_rescaled_time_units(a):
    response = singular_values_response(
        ct.tf([a], [1, a]), omega=[a, 2 * a, 3 * a])
    # |a/(a + jka)| = 1/sqrt(1 + k^2): 1/sqrt(2), 1/sqrt(5), 1/sqrt(10)
    expected = [[1 / np.sqrt(2), 1 / np.sqrt(5), 1 / np.sqrt(10)]]
    np.testing.assert_allclose(_values(response), expected, rtol=1e-8)


def test_omega_limits_and_omega_num():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.1, 100.0], omega_num=17)
    assert len(response.omega) == 17
    np.testing.assert_allclose(
        [response.omega[0], response.omega[-1]], [0.1, 100.0], rtol=1e-10)
    # 1/sqrt(1 + w^2) at every returned frequency
    np.testing.assert_allclose(
        _values(response), [1 / np.sqrt(1 + response.omega**2)], rtol=1e-10)


def test_omega_limits_in_hz():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[1.0, 100.0], omega_num=11, Hz=True)
    # limits given in Hz; omega is in rad/s: 2*pi*1, 2*pi*100
    np.testing.assert_allclose(
        [response.omega[0], response.omega[-1]],
        [2 * np.pi, 200 * np.pi], rtol=1e-10)


def test_two_element_omega_list_is_same_as_omega_limits():
    sys = ct.tf([1], [1, 1])
    a = singular_values_response(sys, omega=[0.1, 10.0], omega_num=9)
    b = singular_values_response(sys, omega_limits=[0.1, 10.0], omega_num=9)
    assert len(a.omega) == 9
    np.testing.assert_allclose(a.omega, b.omega, rtol=1e-12)
    np.testing.assert_allclose(_values(a), _values(b), rtol=1e-12)


@pytest.mark.parametrize("Hz, unit", [(False, 1.0), (True, 2 * np.pi)])
def test_automatic_limits_are_full_decades(Hz, unit):
    response = singular_values_response(ct.tf([1], [1, 3]), Hz=Hz)
    ends = np.array([response.omega[0], response.omega[-1]]) / unit
    np.testing.assert_allclose(ends, 10.0**np.round(np.log10(ends)), rtol=1e-8)


def test_second_call_with_new_omega():
    sys = ct.tf([1], [1, 1])
    singular_values_response(sys, omega=[0.1, 0.2, 0.3])
    response = singular_values_response(sys, omega=[1.0, 2.0, 3.0])
    np.testing.assert_allclose(response.omega, [1, 2, 3], rtol=1e-12)
    # 1/sqrt(1 + w^2): 1/sqrt(2), 1/sqrt(5), 1/sqrt(10)
    expected = [[1 / np.sqrt(2), 1 / np.sqrt(5), 1 / np.sqrt(10)]]
    np.testing.assert_allclose(_values(response), expected, rtol=1e-10)


def test_second_call_after_changing_default_number_of_samples(monkeypatch):
    sys = ct.tf([1], [1, 1])
    key = 'freqplot.number_of_samples'
    monkeypatch.setitem(ct.config.defaults, key, 23)
    first = singular_values_response(sys, omega_limits=[0.1, 10.0])
    assert len(first.omega) == 23
    monkeypatch.setitem(ct.config.defaults, key, 41)
    second = singular_values_response(sys, omega_limits=[0.1, 10.0])
    assert len(second.omega) == 41


# LOOKS WRONG: the return value is documented as one `FrequencyResponseData`, but `sysdata` may be a list of systems; I would expect a list of responses to be documented for list input, since one object with singular values as outputs does not describe several systems.

# NOT SETTLED: the order of the singular values across output channels is not stated (these tests sort them); is output 0 always the largest at each frequency?
