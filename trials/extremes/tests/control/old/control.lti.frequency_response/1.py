import numpy as np
import pytest

import control as ct
from control.lti import frequency_response


def first_order():
    # G(s) = 1 / (s + 1)
    return ct.tf([1], [1, 1])


def mimo_3x2():
    # G(s) = C B / (s + 1) = [[1, 2], [3, 6], [5, 10]] / (s + 1)
    return ct.ss([[-1]], [[1, 2]], [[1], [3], [5]], np.zeros((3, 2)))


MIMO_GAIN = np.array([[1, 2], [3, 6], [5, 10]])


def test_siso_first_order_values():
    mag, phase, omega = frequency_response(first_order(), [0.1, 1.0, 10.0])
    # |G| = 1/sqrt(1 + w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    np.testing.assert_allclose(
        mag, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])
    # arg G = -atan(w): -atan(0.1), -pi/4, -atan(10)
    np.testing.assert_allclose(
        phase, [-np.arctan(0.1), -np.pi / 4, -np.arctan(10)])
    np.testing.assert_allclose(omega, [0.1, 1.0, 10.0])


def test_response_attributes_and_type():
    r = frequency_response(first_order(), [0.5, 1.0, 2.0])
    assert isinstance(r, ct.FrequencyResponseData)
    # |G| = 1/sqrt(1.25), 1/sqrt(2), 1/sqrt(5)
    np.testing.assert_allclose(
        r.magnitude, [1 / np.sqrt(1.25), 1 / np.sqrt(2), 1 / np.sqrt(5)])
    # arg G = -atan(0.5), -atan(1), -atan(2)
    np.testing.assert_allclose(
        r.phase, [-np.arctan(0.5), -np.pi / 4, -np.arctan(2)])
    np.testing.assert_allclose(r.omega, [0.5, 1.0, 2.0])


def test_unsorted_omega_is_sorted():
    mag, phase, omega = frequency_response(first_order(), [10.0, 0.1, 1.0])
    np.testing.assert_allclose(omega, [0.1, 1.0, 10.0])
    # in sorted order: 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    np.testing.assert_allclose(
        mag, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])
    np.testing.assert_allclose(
        phase, [-np.arctan(0.1), -np.pi / 4, -np.arctan(10)])


@pytest.mark.parametrize("omega_in", [
    (0.5, 1.0, 2.0),
    np.array([0.5, 1.0, 2.0]),
])
def test_tuple_and_array_omega(omega_in):
    mag, phase, omega = frequency_response(first_order(), omega_in)
    np.testing.assert_allclose(omega, [0.5, 1.0, 2.0])
    # 1/sqrt(1 + 0.25), 1/sqrt(2), 1/sqrt(5)
    np.testing.assert_allclose(
        mag, [1 / np.sqrt(1.25), 1 / np.sqrt(2), 1 / np.sqrt(5)])


def test_scalar_omega_values():
    mag, phase, omega = frequency_response(first_order(), 1.0)
    # G(j) = 1/(1 + j): magnitude 1/sqrt(2), phase -pi/4
    np.testing.assert_allclose(np.ravel(mag), [1 / np.sqrt(2)])
    np.testing.assert_allclose(np.ravel(phase), [-np.pi / 4])
    np.testing.assert_allclose(np.ravel(omega), [1.0])


def test_phase_is_wrapped():
    # G = 1/s^3, G(j2) = 1/(-8j) = j/8
    sys = ct.tf([1], [1, 0, 0, 0])
    mag, phase, omega = frequency_response(sys, [1.0, 2.0, 4.0])
    # 1/1^3, 1/2^3, 1/4^3
    np.testing.assert_allclose(mag, [1, 1 / 8, 1 / 64])
    # unwrapped -3*pi/2 wraps to +pi/2
    np.testing.assert_allclose(phase, [np.pi / 2] * 3)


def test_state_space_with_feedthrough():
    sys = ct.ss([[-1, -2], [3, -4]], [[5], [7]], [[6, 8]], [[9]])
    w = np.array([0.1, 1.0, 10.0])
    mag, phase, omega = frequency_response(sys, w)
    # det(sI - A) = (s+1)(s+4) + 6 = s^2 + 5s + 10
    # C adj(sI - A) B = 6(5s + 6) + 8(7s + 22) = 86s + 212
    # G = 9 + (86s + 212)/den = (9s^2 + 131s + 302)/(s^2 + 5s + 10)
    s = 1j * w
    expected = (9 * s**2 + 131 * s + 302) / (s**2 + 5 * s + 10)
    np.testing.assert_allclose(mag * np.exp(1j * phase), expected)


def test_discrete_time_unit_circle():
    dt = 0.1
    sys = ct.tf([1], [1, -0.5], dt)
    # w*dt = pi/4, pi/2, 3*pi/4
    w = np.array([np.pi / 4, np.pi / 2, 3 * np.pi / 4]) / dt
    mag, phase, omega = frequency_response(sys, w)
    # G = 1/(exp(j*w*dt) - 0.5)
    expected = 1 / (np.exp(1j * w * dt) - 0.5)
    np.testing.assert_allclose(mag * np.exp(1j * phase), expected)
    # at z = j: |G| = 1/sqrt(1.25); phase = -(pi - atan(2))
    np.testing.assert_allclose(mag[1], 1 / np.sqrt(1.25))
    np.testing.assert_allclose(phase[1], -(np.pi - np.arctan(2)))
    np.testing.assert_allclose(omega, w)


def test_mimo_values_and_indexing():
    w = np.array([0.5, 1.0, 2.0, 4.0])
    mag, phase, omega = frequency_response(mimo_3x2(), w)
    assert mag.shape == (3, 2, 4)
    assert phase.shape == (3, 2, 4)
    # mag[i, j, k] = K[i, j] / sqrt(1 + w[k]^2)
    np.testing.assert_allclose(mag, MIMO_GAIN[:, :, None] / np.sqrt(1 + w**2))
    # every entry has phase -atan(w[k])
    np.testing.assert_allclose(
        phase, np.broadcast_to(-np.arctan(w), (3, 2, 4)))


def test_squeeze_false_siso_keeps_all_indices():
    mag, phase, omega = frequency_response(
        first_order(), [0.5, 1.0, 2.0], squeeze=False)
    # 1 output, 1 input, 3 frequencies
    assert mag.shape == (1, 1, 3)
    assert phase.shape == (1, 1, 3)


def test_squeeze_true_siso_is_1d():
    mag, phase, omega = frequency_response(
        first_order(), [0.5, 1.0, 2.0], squeeze=True)
    assert mag.shape == (3,)
    assert phase.shape == (3,)


@pytest.mark.parametrize("squeeze, shape", [
    (None, (1, 2, 3)),   # not SISO: output, input, frequency
    (False, (1, 2, 3)),  # keep all indices
    (True, (2, 3)),      # single output axis removed
])
def test_squeeze_miso(squeeze, shape, monkeypatch):
    monkeypatch.setitem(
        ct.config.defaults, 'control.squeeze_frequency_response', None)
    sys = ct.ss([[-1]], [[1, 2]], [[1]], [[0, 0]])
    mag, phase, omega = frequency_response(
        sys, [0.5, 1.0, 2.0], squeeze=squeeze)
    assert mag.shape == shape
    assert phase.shape == shape


def test_squeeze_default_from_config(monkeypatch):
    monkeypatch.setitem(
        ct.config.defaults, 'control.squeeze_frequency_response', False)
    mag, phase, omega = frequency_response(first_order(), [0.5, 1.0, 2.0])
    assert mag.shape == (1, 1, 3)
    assert phase.shape == (1, 1, 3)


def test_omega_limits_and_omega_num():
    mag, phase, omega = frequency_response(
        first_order(), omega_limits=[0.2, 50.0], omega_num=17)
    assert len(omega) == 17
    assert np.all(np.diff(omega) > 0)
    assert omega[0] >= 0.2 * (1 - 1e-9)
    assert omega[-1] <= 50.0 * (1 + 1e-9)
    # |G| = 1/sqrt(1 + w^2), phase = -atan(w)
    np.testing.assert_allclose(mag, 1 / np.sqrt(1 + omega**2))
    np.testing.assert_allclose(phase, -np.arctan(omega))


def test_two_element_omega_list_acts_as_limits():
    a = frequency_response(first_order(), [1.0, 10.0], omega_num=13)
    b = frequency_response(
        first_order(), omega_limits=[1.0, 10.0], omega_num=13)
    assert len(a.omega) == 13
    np.testing.assert_allclose(a.omega, b.omega)
    np.testing.assert_allclose(a.magnitude, b.magnitude)
    np.testing.assert_allclose(a.phase, b.phase)


def test_limits_and_num_ignored_when_omega_given():
    mag, phase, omega = frequency_response(
        first_order(), [0.5, 1.0, 2.0],
        omega_limits=[100.0, 1000.0], omega_num=50)
    np.testing.assert_allclose(omega, [0.5, 1.0, 2.0])


def test_default_omega_num_from_config(monkeypatch):
    monkeypatch.setitem(
        ct.config.defaults, 'freqplot.number_of_samples', 37)
    mag, phase, omega = frequency_response(first_order())
    assert len(omega) == 37
    assert len(mag) == 37
    assert len(phase) == 37


@pytest.mark.parametrize("hz, unit", [
    (True, 2 * np.pi),  # decade in Hz: f = w / (2*pi)
    (False, 1.0),       # decade in rad/s
])
def test_automatic_limits_are_full_decades(hz, unit):
    mag, phase, omega = frequency_response(first_order(), Hz=hz)
    decades = np.log10(np.array([omega[0], omega[-1]]) / unit)
    np.testing.assert_allclose(decades, np.round(decades), atol=1e-9)
    # omega is still in rad/s, so G(j*omega) uses it directly
    np.testing.assert_allclose(mag, 1 / np.sqrt(1 + omega**2))


def test_list_of_systems():
    systems = [first_order(), ct.tf([2], [1, 2])]
    result = frequency_response(systems, [0.5, 1.0, 2.0])
    assert type(result).__name__ == 'FrequencyResponseList'
    assert len(result) == 2
    w = np.array([0.5, 1.0, 2.0])
    # |1/(jw + 1)| = 1/sqrt(1 + w^2)
    np.testing.assert_allclose(result[0].magnitude, 1 / np.sqrt(1 + w**2))
    # |2/(jw + 2)| = 2/sqrt(4 + w^2)
    np.testing.assert_allclose(result[1].magnitude, 2 / np.sqrt(4 + w**2))
    # arg = -atan(w/2)
    np.testing.assert_allclose(result[1].phase, -np.arctan(w / 2))


def test_list_of_systems_common_automatic_omega():
    result = frequency_response(
        [ct.tf([1], [1, 0.01]), ct.tf([100], [1, 100])])
    np.testing.assert_allclose(result[0].omega, result[1].omega)


# LOOKS WRONG: magnitude is 1D if "the system is SISO and squeeze is not True", I would expect "squeeze is None", because squeeze=False is also "not True" yet is documented to keep all indices (3D).
# LOOKS WRONG: a two-element `omega` list is "equivalent to providing omega_limits", I would expect it to be two evaluation frequencies, because `omega` is documented as the frequencies at which the system is evaluated, so exactly two points cannot be requested as a list.
# LOOKS WRONG: non-SISO output is "3D, indexed by the output, input, and, if omega is array_like, frequency", I would expect 2D for scalar omega (or 3D always), because without a frequency index only two axes remain.
