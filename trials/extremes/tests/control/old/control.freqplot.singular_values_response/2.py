import numpy as np
import pytest

import control as ct
from control.freqplot import singular_values_response


def _values(response):
    """Return response data as a (number of singular values, nfreq) array."""
    data = np.asarray(response.frdata)
    assert data.ndim == 3
    assert data.shape[1] == 1  # documented: a single input
    np.testing.assert_allclose(np.imag(data), 0, atol=1e-12)  # singular values are real
    return np.real(data[:, 0, :])


def _sorted_values(response):
    """Singular values sorted largest first at each frequency."""
    return np.sort(_values(response), axis=0)[::-1]


def _is_full_decade(x):
    return np.isclose(np.log10(x), np.round(np.log10(x)), rtol=0, atol=1e-9)


def test_returns_frequency_response_data():
    sys = ct.tf([1], [1, 1])
    response = singular_values_response(sys, omega=np.array([0.1, 1.0, 10.0]))
    assert isinstance(response, ct.FrequencyResponseData)
    assert response.ninputs == 1
    assert response.noutputs == 1  # 1x1 system has one singular value


def test_siso_first_order_values():
    omega = np.array([0.1, 1.0, 10.0])
    response = singular_values_response(ct.tf([1], [1, 1]), omega=omega)
    # |1/(jw+1)| = 1/sqrt(1+w^2)
    expected = [
        0.9950371902,  # 1/sqrt(1.01)
        0.7071067812,  # 1/sqrt(2)
        0.0995037190,  # 1/sqrt(101)
    ]
    np.testing.assert_allclose(response.omega, omega)
    np.testing.assert_allclose(_values(response)[0], expected, rtol=1e-8)


def test_diagonal_static_gain():
    D = np.array([[3.0, 0.0], [0.0, -4.0]])
    response = singular_values_response(
        ct.ss([], [], [], D), omega=np.array([0.1, 1.0, 10.0]))
    assert response.noutputs == 2
    # singular values are the absolute diagonal entries: |-4| = 4, |3| = 3
    expected = np.array([[4.0] * 3, [3.0] * 3])
    np.testing.assert_allclose(_sorted_values(response), expected)


def test_non_normal_matrix_uses_singular_values_not_eigenvalues():
    D = np.array([[1.0, 1.0], [0.0, 1.0]])
    response = singular_values_response(
        ct.ss([], [], [], D), omega=np.array([0.5, 2.0, 3.0]))
    # D^T D = [[1, 1], [1, 2]], eigenvalues (3 +/- sqrt(5))/2
    # square roots: (sqrt(5)+1)/2 and (sqrt(5)-1)/2 (both eigenvalues of D are 1)
    expected = np.array([[1.6180339887] * 3, [0.6180339887] * 3])
    np.testing.assert_allclose(_sorted_values(response), expected, rtol=1e-8)


def test_tall_system_has_min_dimension_outputs():
    D = np.array([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]])  # 3 outputs, 2 inputs
    response = singular_values_response(
        ct.ss([], [], [], D), omega=np.array([1.0, 2.0, 3.0]))
    assert response.noutputs == 2  # min(3, 2)
    assert response.ninputs == 1
    expected = np.array([[4.0] * 3, [3.0] * 3])
    np.testing.assert_allclose(_sorted_values(response), expected)


@pytest.mark.parametrize("D", [
    np.array([[3.0, 4.0]]),    # 1 output, 2 inputs
    np.array([[3.0], [4.0]]),  # 2 outputs, 1 input
])
def test_vector_gain_has_one_singular_value(D):
    response = singular_values_response(
        ct.ss([], [], [], D), omega=np.array([1.0, 2.0, 3.0]))
    assert response.noutputs == 1
    # Euclidean norm: sqrt(3^2 + 4^2) = 5
    np.testing.assert_allclose(_values(response), np.full((1, 3), 5.0))


def test_documented_mimo_example():
    den = [75, 1]
    G = ct.tf([[[87.8], [-86.4]], [[108.2], [-109.6]]],
              [[den, den], [den, den]])
    omega = np.array([1e-4, 1 / 75, 1.0, 10.0])
    response = singular_values_response(G, omega=omega)
    assert response.noutputs == 2
    assert response.ninputs == 1
    # K = [[87.8, -86.4], [108.2, -109.6]]
    # trace(K^T K) = 87.8^2 + 86.4^2 + 108.2^2 + 109.6^2 = 38893.2
    # det(K) = 87.8*(-109.6) - (-86.4)*108.2 = -274.4
    trace, det = 38893.2, -274.4
    root = np.sqrt(trace**2 - 4 * det**2)
    k = np.sqrt([(trace + root) / 2, (trace - root) / 2])  # about 197.2, 1.39
    # common scalar factor |1/(75jw + 1)| = 1/sqrt(1 + (75w)^2)
    expected = k[:, None] / np.sqrt(1 + (75 * omega)**2)
    np.testing.assert_allclose(_sorted_values(response), expected, rtol=1e-7)


def test_complex_frequency_response_matrix():
    # G(s) = [[1/(s+1), 0], [0, s/(s+1)]]
    G = ct.tf([[[1], [0]], [[0], [1, 0]]],
              [[[1, 1], [1]], [[1], [1, 1]]])
    omega = np.array([0.5, 2.0])
    response = singular_values_response(G, omega=omega)
    # magnitudes: 1/sqrt(1+w^2) and w/sqrt(1+w^2)
    # w=0.5: 1/sqrt(1.25)=0.894427, 0.5/sqrt(1.25)=0.447214
    # w=2:   1/sqrt(5)=0.447214,    2/sqrt(5)=0.894427
    expected = np.array([[0.8944271910, 0.8944271910],
                         [0.4472135955, 0.4472135955]])
    np.testing.assert_allclose(_sorted_values(response), expected, rtol=1e-8)


def test_discrete_time_system():
    sys = ct.tf([1], [1, -0.5], 1.0)
    response = singular_values_response(sys, omega=np.array([np.pi / 2]))
    # z = exp(j*pi/2) = j, |1/(j - 0.5)| = 1/sqrt(1.25) = 0.894427
    np.testing.assert_allclose(_values(response), [[0.8944271910]], rtol=1e-8)


@pytest.mark.parametrize("Hz, scale", [
    (False, 1.0),        # limits in rad/s
    (True, 2 * np.pi),   # limits in Hz: rad/s = 2*pi*Hz
])
def test_omega_limits_and_num(Hz, scale):
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.2, 30.0], omega_num=37, Hz=Hz)
    omega = response.omega
    assert len(omega) == 37
    assert np.all(np.diff(omega) > 0)
    np.testing.assert_allclose(omega[0], 0.2 * scale)
    np.testing.assert_allclose(omega[-1], 30.0 * scale)
    # values must correspond to the returned frequencies in rad/s
    np.testing.assert_allclose(
        _values(response)[0], 1 / np.sqrt(1 + omega**2), rtol=1e-8)


def test_two_element_omega_list_is_equivalent_to_omega_limits():
    sys = ct.tf([1], [1, 1])
    a = singular_values_response(sys, omega=[0.2, 30.0], omega_num=25)
    b = singular_values_response(sys, omega_limits=[0.2, 30.0], omega_num=25)
    assert len(a.omega) == 25
    np.testing.assert_allclose(a.omega, b.omega)
    np.testing.assert_allclose(_values(a), _values(b))


def test_default_number_of_samples():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.1, 10.0])
    expected = ct.config.defaults['freqplot.number_of_samples']  # documented default
    assert len(response.omega) == expected


@pytest.mark.parametrize("Hz, unit", [
    (False, 1.0),        # full decades in rad/s
    (True, 2 * np.pi),   # full decades in Hz
])
def test_automatic_limits_are_full_decades(Hz, unit):
    response = singular_values_response(ct.tf([1], [1, 3]), Hz=Hz)
    assert _is_full_decade(response.omega[0] / unit)
    assert _is_full_decade(response.omega[-1] / unit)
    np.testing.assert_allclose(
        _values(response)[0], 1 / np.sqrt(9 + response.omega**2), rtol=1e-8)


# LOOKS WRONG: `omega` is stated to be in rad/sec, but a two-element `omega` is called equivalent to `omega_limits`, which is in Hz when Hz=True; I would expect the two-element exception to be stated under `omega`, since the two statements give different units.
# LOOKS WRONG: the return value is stated to be a single `FrequencyResponseData`, but `sysdata` may be a list of systems; I would expect a list of responses (one per system) to be documented for that case.
# LOOKS WRONG: `omega_limits` is described as limiting the "plotted frequency range", but this function returns data and does not plot; I would expect "computed frequency range".
# NOT SETTLED: the order of the singular values across the outputs is not stated (these tests sort them); is output 0 guaranteed to be the largest at every frequency?
