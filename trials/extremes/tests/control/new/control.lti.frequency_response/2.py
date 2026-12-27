import numpy as np
import pytest

import control as ct
from control.lti import frequency_response


def first_order():
    # G(s) = 1 / (s + 1)
    return ct.tf([1], [1, 1])


def mimo_system():
    # G[0,0] = 1/(s+1), G[0,1] = 2/(s+2), G[1,0] = 3/(s+3), G[1,1] = 4/(s+4)
    num = [[[1], [2]], [[3], [4]]]
    den = [[[1, 1], [1, 2]], [[1, 3], [1, 4]]]
    return ct.tf(num, den)


def check(response, mag, phase, rtol=1e-9):
    np.testing.assert_allclose(response.magnitude, mag, rtol=rtol, atol=0)
    np.testing.assert_allclose(response.phase, phase, rtol=rtol, atol=0)


def test_siso_first_order_values():
    response = frequency_response(first_order(), [0.1, 1.0, 10.0])
    # |G| = 1/sqrt(1 + w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    mag = [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)]
    # arg G = -atan(w): -atan(0.1), -pi/4, -atan(10)
    phase = [-np.arctan(0.1), -np.pi / 4, -np.arctan(10)]
    check(response, mag, phase)
    np.testing.assert_allclose(response.omega, [0.1, 1.0, 10.0], rtol=1e-12)


def test_tuple_unpacking_gives_mag_phase_omega():
    mag, phase, omega = frequency_response(first_order(), [0.1, 1.0, 10.0])
    # 1/sqrt(1 + w^2)
    np.testing.assert_allclose(
        mag, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)], rtol=1e-9)
    # -atan(w)
    np.testing.assert_allclose(
        phase, [-np.arctan(0.1), -np.pi / 4, -np.arctan(10)], rtol=1e-9)
    np.testing.assert_allclose(omega, [0.1, 1.0, 10.0], rtol=1e-12)


def test_unsorted_frequencies_are_sorted_before_evaluation():
    response = frequency_response(first_order(), [10.0, 0.1, 1.0])
    np.testing.assert_allclose(response.omega, [0.1, 1.0, 10.0], rtol=1e-12)
    # values follow the sorted order: 1/sqrt(1 + w^2)
    np.testing.assert_allclose(
        response.magnitude,
        [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)], rtol=1e-9)


def test_scalar_frequency_siso_value():
    response = frequency_response(first_order(), 1.0)
    # |1/(1+j)| = 1/sqrt(2), arg = -pi/4
    np.testing.assert_allclose(
        np.squeeze(response.magnitude), 1 / np.sqrt(2), rtol=1e-9)
    np.testing.assert_allclose(
        np.squeeze(response.phase), -np.pi / 4, rtol=1e-9)


def test_state_space_with_feedthrough():
    sys = ct.ss([[-1.0]], [[1.0]], [[1.0]], [[1.0]])
    response = frequency_response(sys, np.array([1.0]))
    # G(j) = 1/(j+1) + 1 = 1.5 - 0.5j
    # |G| = sqrt(2.25 + 0.25) = sqrt(2.5), arg = -atan(0.5/1.5) = -atan(1/3)
    check(response, [np.sqrt(2.5)], [-np.arctan(1 / 3)])


def test_phase_is_wrapped():
    sys = ct.tf([1], [1, 3, 3, 1])  # 1/(s+1)^3
    response = frequency_response(sys, [10.0])
    # |G| = 101^(-3/2)
    # unwrapped arg = -3 atan(10) = -4.41 rad; wrapped = 2 pi - 3 atan(10)
    check(response, [101 ** -1.5], [2 * np.pi - 3 * np.arctan(10)])


def test_discrete_time_on_unit_circle():
    dt = 0.1
    sys = ct.tf([1], [1, -0.5], dt)  # 1/(z - 0.5)
    w = np.array([1.0, 5.0, 20.0])
    response = frequency_response(sys, w)
    # z - 0.5 = (cos(w dt) - 0.5) + j sin(w dt)
    # |G| = 1/sqrt(1.25 - cos(w dt)); arg = -atan2(sin(w dt), cos(w dt) - 0.5)
    mag = 1 / np.sqrt(1.25 - np.cos(w * dt))
    phase = -np.arctan2(np.sin(w * dt), np.cos(w * dt) - 0.5)
    check(response, mag, phase)


def test_mimo_shape_and_values():
    w = np.array([0.5, 2.0, 7.0])
    response = frequency_response(mimo_system(), w)
    assert response.magnitude.shape == (2, 2, 3)
    assert response.phase.shape == (2, 2, 3)
    gain = np.array([[1, 2], [3, 4]])[:, :, None]
    pole = np.array([[1, 2], [3, 4]])[:, :, None]
    # k/(jw + p): |.| = k/sqrt(w^2 + p^2), arg = -atan(w/p)
    check(response, gain / np.sqrt(w**2 + pole**2), -np.arctan(w / pole))


def test_mimo_scalar_frequency_is_two_dimensional():
    response = frequency_response(mimo_system(), 2.0)
    assert response.magnitude.shape == (2, 2)
    # k/sqrt(4 + p^2)
    mag = [[1 / np.sqrt(5), 2 / np.sqrt(8)], [3 / np.sqrt(13), 4 / np.sqrt(20)]]
    # -atan(2/p)
    phase = [[-np.arctan(2), -np.arctan(1)],
             [-np.arctan(2 / 3), -np.arctan(0.5)]]
    check(response, mag, phase)


def test_siso_squeeze_false_keeps_all_axes():
    response = frequency_response(first_order(), [0.1, 1.0, 10.0],
                                  squeeze=False)
    assert response.magnitude.shape == (1, 1, 3)
    assert response.phase.shape == (1, 1, 3)


def test_siso_squeeze_true_scalar_frequency_removes_all_axes():
    response = frequency_response(first_order(), 1.0, squeeze=True)
    assert np.shape(response.magnitude) == ()
    assert np.shape(response.phase) == ()


def test_single_input_two_output_squeeze_behaviour():
    sys = ct.ss([[-1.0]], [[1.0]], [[1.0], [2.0]], [[0.0], [0.0]])
    kept = frequency_response(sys, [1.0, 2.0, 3.0])
    assert kept.magnitude.shape == (2, 1, 3)
    squeezed = frequency_response(sys, [1.0, 2.0, 3.0], squeeze=True)
    assert squeezed.magnitude.shape == (2, 3)
    w = np.array([1.0, 2.0, 3.0])
    # [1, 2]/sqrt(1 + w^2)
    np.testing.assert_allclose(
        squeezed.magnitude,
        np.array([[1.0], [2.0]]) / np.sqrt(1 + w**2), rtol=1e-9)


def test_very_small_gain_transfer_function():
    response = frequency_response(ct.tf([1e-12], [1, 1]), [1.0])
    # 1e-12/sqrt(2), -pi/4
    check(response, [1e-12 / np.sqrt(2)], [-np.pi / 4])


def test_very_large_gain_transfer_function():
    response = frequency_response(ct.tf([1e12], [1, 1]), [1.0])
    # 1e12/sqrt(2), -pi/4
    check(response, [1e12 / np.sqrt(2)], [-np.pi / 4])


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain_state_space(gain):
    sys = ct.ss([[-1.0]], [[gain]], [[1.0]], [[0.0]])
    response = frequency_response(sys, [1.0])
    # gain/sqrt(2), -pi/4
    check(response, [gain / np.sqrt(2)], [-np.pi / 4])


def test_very_high_frequency_gives_very_small_magnitude():
    response = frequency_response(first_order(), [1e12])
    # 1/sqrt(1 + 1e24) = 1e-12; -atan(1e12) = -(pi/2 - 1e-12)
    check(response, [1e-12], [-(np.pi / 2 - 1e-12)])


def test_very_low_frequency_integrator_gives_very_large_magnitude():
    response = frequency_response(ct.tf([1], [1, 0]), [1e-12])
    # 1/(j 1e-12): magnitude 1e12, phase -pi/2
    check(response, [1e12], [-np.pi / 2])


@pytest.mark.parametrize("a", [1e-12, 1e12])
def test_extreme_time_units(a):
    # a/(s + a) evaluated at w = a: 1/(1 + j)
    response = frequency_response(ct.tf([a], [1, a]), [a])
    check(response, [1 / np.sqrt(2)], [-np.pi / 4])
    np.testing.assert_allclose(response.omega, [a], rtol=1e-12)


def test_list_of_systems():
    systems = [first_order(), ct.tf([2], [1, 2])]
    responses = frequency_response(systems, [1.0, 2.0, 3.0])
    assert len(responses) == 2
    w = np.array([1.0, 2.0, 3.0])
    # 1/sqrt(w^2 + 1) and 2/sqrt(w^2 + 4)
    np.testing.assert_allclose(
        responses[0].magnitude, 1 / np.sqrt(w**2 + 1), rtol=1e-9)
    np.testing.assert_allclose(
        responses[1].magnitude, 2 / np.sqrt(w**2 + 4), rtol=1e-9)


def test_list_of_systems_uses_common_frequencies():
    responses = frequency_response([ct.tf([1], [1, 0.01]),
                                    ct.tf([1], [1, 100])])
    np.testing.assert_allclose(
        responses[0].omega, responses[1].omega, rtol=1e-12)


def test_omega_limits_and_num():
    response = frequency_response(
        first_order(), omega_limits=[0.5, 50.0], omega_num=17)
    w = response.omega
    assert len(w) == 17
    assert np.all(np.diff(w) > 0)
    assert w[0] >= 0.5 * (1 - 1e-12)
    assert w[-1] <= 50.0 * (1 + 1e-12)
    # 1/sqrt(1 + w^2)
    np.testing.assert_allclose(
        response.magnitude, 1 / np.sqrt(1 + w**2), rtol=1e-9)


def test_two_element_list_is_equivalent_to_limits():
    a = frequency_response(first_order(), [1.0, 100.0], omega_num=7)
    b = frequency_response(first_order(), omega_limits=[1.0, 100.0],
                           omega_num=7)
    assert len(a.omega) == 7
    np.testing.assert_allclose(a.omega, b.omega, rtol=1e-12)
    np.testing.assert_allclose(a.magnitude, b.magnitude, rtol=1e-12)


def test_limits_and_num_ignored_when_omega_given():
    response = frequency_response(
        first_order(), [0.1, 1.0, 10.0], omega_limits=[100.0, 1000.0],
        omega_num=25)
    np.testing.assert_allclose(response.omega, [0.1, 1.0, 10.0], rtol=1e-12)


@pytest.mark.parametrize("Hz, unit", [(False, 1.0), (True, 2 * np.pi)])
def test_automatic_limits_are_full_decades(Hz, unit):
    response = frequency_response(first_order(), Hz=Hz)
    # omega is in rad/s; limits are decades in rad/s, or in Hz (omega / 2 pi)
    exponents = np.log10(response.omega[[0, -1]] / unit)
    np.testing.assert_allclose(exponents, np.round(exponents), atol=1e-9)
    # 1/sqrt(1 + w^2) with w in rad/s
    np.testing.assert_allclose(
        response.magnitude, 1 / np.sqrt(1 + response.omega**2), rtol=1e-9)


def test_second_call_with_new_frequencies():
    sys = first_order()
    frequency_response(sys, [0.1, 1.0, 10.0])
    response = frequency_response(sys, [2.0, 3.0, 4.0])
    # 1/sqrt(1 + w^2): 1/sqrt(5), 1/sqrt(10), 1/sqrt(17)
    np.testing.assert_allclose(
        response.magnitude,
        [1 / np.sqrt(5), 1 / np.sqrt(10), 1 / np.sqrt(17)], rtol=1e-9)
    np.testing.assert_allclose(response.omega, [2.0, 3.0, 4.0], rtol=1e-12)


def test_second_call_after_changing_default_number_of_samples(monkeypatch):
    sys = first_order()
    key = 'freqplot.number_of_samples'
    monkeypatch.setitem(ct.config.defaults, key, 11)
    assert len(frequency_response(sys).omega) == 11
    monkeypatch.setitem(ct.config.defaults, key, 23)
    assert len(frequency_response(sys).omega) == 23


def test_second_call_after_changing_default_squeeze(monkeypatch):
    sys = first_order()
    key = 'control.squeeze_frequency_response'
    monkeypatch.setitem(ct.config.defaults, key, False)
    first = frequency_response(sys, [1.0, 2.0, 3.0])
    assert first.magnitude.shape == (1, 1, 3)
    monkeypatch.setitem(ct.config.defaults, key, True)
    second = frequency_response(sys, [1.0, 2.0, 3.0])
    assert second.magnitude.shape == (3,)


# LOOKS WRONG: `omega` is "a list, tuple, array" of frequencies to evaluate, yet a two-element list is "equivalent to providing omega_limits"; I would expect two listed frequencies to be evaluated or the exception stated under the first description, because both cannot hold.

# NOT SETTLED: a SISO system with scalar omega and default squeeze is "1D, indexed by frequency", but the frequency axis is described only for array_like omega; should the result have shape (1,) or ()?
