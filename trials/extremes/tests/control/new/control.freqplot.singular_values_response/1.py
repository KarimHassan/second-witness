import numpy as np
import pytest
import control as ct
from control.freqplot import singular_values_response


def _values(response):
    """Return singular values as (k, n_freq), sorted largest first per frequency."""
    data = np.asarray(response.frdata)
    assert data.ndim == 3
    assert data.shape[1] == 1  # documented: single input
    np.testing.assert_array_equal(np.imag(data), 0)  # singular values are real
    values = np.real(data[:, 0, :])
    assert np.all(values >= 0)
    return np.sort(values, axis=0)[::-1]


def _check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def _example_system(scale=1.0):
    num = [[[87.8 * scale], [-86.4 * scale]], [[108.2 * scale], [-109.6 * scale]]]
    den = [75, 1]
    return ct.tf(num, [[den, den], [den, den]])


def _example_expected(omega, scale=1.0):
    # G(jw) = M / (75jw + 1), M = [[87.8, -86.4], [108.2, -109.6]]
    # trace(M'M) = 87.8^2 + 86.4^2 + 108.2^2 + 109.6^2 = 38893.2
    # det(M) = 87.8*(-109.6) - (-86.4)*108.2 = -274.4
    # s1^2 = (trace + sqrt(trace^2 - 4 det^2)) / 2, and s2 = |det| / s1
    trace, det = 38893.2, 274.4
    s1 = np.sqrt((trace + np.sqrt(trace**2 - 4 * det**2)) / 2)
    s2 = det / s1
    gain = scale / np.sqrt(1 + (75 * np.asarray(omega)) ** 2)  # |1/(75jw+1)|
    return np.vstack([s1 * gain, s2 * gain])


def test_siso_first_order():
    omega = np.array([0.1, 1.0, 10.0])
    response = singular_values_response(ct.tf([1], [1, 1]), omega=omega)
    _check(response.omega, omega)
    # |1/(jw+1)| = 1/sqrt(1+w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    expected = [[1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)]]
    _check(_values(response), expected)


def test_documentation_example():
    omega = np.logspace(-4, 1, 1000)
    response = singular_values_response(_example_system(), omega=omega)
    _check(response.omega, omega)
    _check(_values(response), _example_expected(omega))


def test_wide_system_has_two_singular_values():
    D = [[3, 0, 0], [0, 0, 4]]
    omega = [0.1, 1.0, 10.0]
    response = singular_values_response(ct.ss([], [], [], D), omega=omega)
    # DD' = diag(9, 16), so singular values are 4 and 3
    _check(_values(response), [[4, 4, 4], [3, 3, 3]])


def test_tall_system_has_one_singular_value():
    D = [[1], [2], [2]]
    omega = [0.1, 1.0, 10.0]
    response = singular_values_response(ct.ss([], [], [], D), omega=omega)
    # sqrt(1^2 + 2^2 + 2^2) = 3
    _check(_values(response), [[3, 3, 3]])


def test_list_of_systems():
    omega = [0.5, 1.0, 2.0]
    systems = [ct.tf([1], [1, 1]), ct.tf([2], [1, 1])]
    responses = singular_values_response(systems, omega=omega)
    assert len(responses) == 2
    # |k/(jw+1)| = k/sqrt(1+w^2), with w^2 = 0.25, 1, 4
    base = 1 / np.sqrt([1.25, 2.0, 5.0])
    _check(_values(responses[0]), [base])
    _check(_values(responses[1]), [2 * base])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_large_gain(scale):
    omega = np.array([1e-3, 1e-2, 1e-1])
    response = singular_values_response(_example_system(scale), omega=omega)
    # every singular value is proportional to the gain
    _check(_values(response), _example_expected(omega, scale))


@pytest.mark.parametrize("tau", [1e-12, 1e12])
def test_very_small_and_large_frequencies(tau):
    omega = np.array([0.1, 1.0, 10.0]) / tau
    response = singular_values_response(ct.tf([1], [tau, 1]), omega=omega)
    _check(response.omega, omega)
    # w*tau = 0.1, 1, 10, so |G| = 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    _check(_values(response), [1 / np.sqrt([1.01, 2.0, 101.0])])


def test_omega_limits_and_omega_num():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.1, 100], omega_num=37)
    omega = response.omega
    assert len(omega) == 37
    _check([omega[0], omega[-1]], [0.1, 100])
    assert np.all(np.diff(omega) > 0)
    _check(_values(response), [1 / np.sqrt(1 + omega**2)])


def test_two_element_omega_is_limits():
    sys = ct.tf([1], [1, 1])
    a = singular_values_response(sys, omega=[0.1, 100], omega_num=25)
    b = singular_values_response(sys, omega_limits=[0.1, 100], omega_num=25)
    assert len(a.omega) == 25
    _check(a.omega, b.omega)
    _check(_values(a), _values(b))


def test_omega_limits_in_hz():
    response = singular_values_response(
        ct.tf([1], [1, 1]), omega_limits=[0.1, 100], omega_num=20, Hz=True)
    omega = response.omega
    # limits in Hz; response frequencies in rad/s = 2 pi f
    _check([omega[0], omega[-1]], [2 * np.pi * 0.1, 2 * np.pi * 100])
    _check(_values(response), [1 / np.sqrt(1 + omega**2)])


def test_automatic_limits_in_hz_are_full_decades():
    response = singular_values_response(ct.tf([1], [1, 1]), Hz=True)
    ends_hz = np.array([response.omega[0], response.omega[-1]]) / (2 * np.pi)
    # a full decade is 10^n Hz with integer n
    _check(ends_hz, 10.0 ** np.round(np.log10(ends_hz)))
    _check(_values(response), [1 / np.sqrt(1 + response.omega**2)])


def test_second_call_with_new_frequencies():
    sys = ct.tf([1], [1, 1])
    singular_values_response(sys, omega=[0.1, 1.0, 10.0])
    omega = np.array([2.0, 3.0, 7.0])
    response = singular_values_response(sys, omega=omega)
    _check(response.omega, omega)
    # 1/sqrt(1+w^2) = 1/sqrt(5), 1/sqrt(10), 1/sqrt(50)
    _check(_values(response), [1 / np.sqrt([5.0, 10.0, 50.0])])


def test_second_call_after_changing_default_sample_count():
    sys = ct.tf([1], [1, 1])
    key = 'freqplot.number_of_samples'
    original = ct.config.defaults[key]
    try:
        for count in (31, 47):
            ct.config.defaults[key] = count
            response = singular_values_response(sys, omega_limits=[0.1, 10])
            assert len(response.omega) == count
            _check(_values(response), [1 / np.sqrt(1 + response.omega**2)])
    finally:
        ct.config.defaults[key] = original


# LOOKS WRONG: "Returns response : FrequencyResponseData" is stated although sysdata may be a list, where I would expect a list of responses, one per system, because one object with a single set of singular values cannot describe several systems.

# NOT SETTLED: the order of the singular values among the outputs (these tests sort them); should output 0 always be the largest at each frequency?
