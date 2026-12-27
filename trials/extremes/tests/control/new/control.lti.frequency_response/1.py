import numpy as np
import pytest

import control
from control.lti import frequency_response


def lowpass():
    # G(s) = 1 / (s + 1)
    return control.tf([1.0], [1.0, 1.0])


def mimo_static_dynamic():
    # 2 states, 2 inputs, 2 outputs:
    # G(s) = [[1/(s+1), 0], [0, 2/(s+2)]]
    return control.ss([[-1.0, 0.0], [0.0, -2.0]],
                      [[1.0, 0.0], [0.0, 2.0]],
                      [[1.0, 0.0], [0.0, 1.0]],
                      [[0.0, 0.0], [0.0, 0.0]])


def check(response, mag, phase, omega, rtol=1e-6):
    np.testing.assert_allclose(response.magnitude, mag, rtol=rtol)
    np.testing.assert_allclose(response.phase, phase, rtol=rtol)
    np.testing.assert_allclose(response.omega, omega, rtol=rtol)


def test_first_order_values():
    w = [0.1, 1.0, 10.0]
    # |G| = 1/sqrt(1 + w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    mag = [1 / np.sqrt(1.01), 1 / np.sqrt(2.0), 1 / np.sqrt(101.0)]
    # arg G = -atan(w)
    phase = [-np.arctan(0.1), -np.pi / 4, -np.arctan(10.0)]
    check(frequency_response(lowpass(), w), mag, phase, w)


def test_tuple_unpacking_order():
    mag, phase, omega = frequency_response(lowpass(), [0.5, 1.0, 2.0])
    # 1/sqrt(1.25), 1/sqrt(2), 1/sqrt(5)
    np.testing.assert_allclose(
        mag, [1 / np.sqrt(1.25), 1 / np.sqrt(2), 1 / np.sqrt(5)], rtol=1e-6)
    # -atan(0.5), -atan(1), -atan(2)
    np.testing.assert_allclose(
        phase, [-np.arctan(0.5), -np.pi / 4, -np.arctan(2.0)], rtol=1e-6)
    np.testing.assert_allclose(omega, [0.5, 1.0, 2.0], rtol=1e-12)


def test_frequencies_are_sorted():
    r = frequency_response(lowpass(), [10.0, 0.1, 1.0])
    np.testing.assert_allclose(r.omega, [0.1, 1.0, 10.0], rtol=1e-12)
    # 1/sqrt(1 + w^2) in sorted order
    np.testing.assert_allclose(
        r.magnitude,
        [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)], rtol=1e-6)


def test_scalar_frequency():
    r = frequency_response(lowpass(), 1.0)
    # G(j1) = 1/(1 + j): magnitude 1/sqrt(2), phase -pi/4
    np.testing.assert_allclose(
        np.ravel(r.magnitude), [1 / np.sqrt(2)], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(r.phase), [-np.pi / 4], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(r.omega), [1.0], rtol=1e-12)


def test_phase_is_wrapped():
    # G = 1/(s+1)^3 = 1/(s^3 + 3 s^2 + 3 s + 1)
    sys = control.tf([1.0], [1.0, 3.0, 3.0, 1.0])
    w = [5.0, 10.0, 20.0]
    # |G| = (1 + w^2)^(-3/2)
    mag = [26.0 ** -1.5, 101.0 ** -1.5, 401.0 ** -1.5]
    # unwrapped -3 atan(w) is below -pi, so add 2 pi
    phase = [2 * np.pi - 3 * np.arctan(x) for x in w]
    check(frequency_response(sys, w), mag, phase, w)


def test_negative_gain_phase():
    sys = control.tf([-1.0], [1.0, 1.0])
    # -1/(1 + j) = -0.5 + 0.5j: magnitude 1/sqrt(2), phase 3 pi/4
    r = frequency_response(sys, 1.0)
    np.testing.assert_allclose(
        np.ravel(r.magnitude), [1 / np.sqrt(2)], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(r.phase), [3 * np.pi / 4], rtol=1e-6)


def test_discrete_time_unit_circle():
    dt = 0.1
    sys = control.tf([1.0], [1.0, -0.5], dt)
    # w*dt = pi/3, pi/2, 2 pi/3
    w = [np.pi / (3 * dt), np.pi / (2 * dt), 2 * np.pi / (3 * dt)]
    # z - 0.5 = j sqrt(3)/2, -0.5 + j, -1 + j sqrt(3)/2
    mag = [2 / np.sqrt(3), 1 / np.sqrt(1.25), 1 / np.sqrt(1.75)]
    # phase = -arg(z - 0.5)
    phase = [-np.pi / 2,
             -np.arctan2(1.0, -0.5),
             -np.arctan2(np.sqrt(3) / 2, -1.0)]
    check(frequency_response(sys, w), mag, phase, w)


def test_mimo_shape_and_values():
    w = np.array([0.5, 1.0, 2.0])
    r = frequency_response(mimo_static_dynamic(), w)
    assert r.magnitude.shape == (2, 2, 3)
    assert r.phase.shape == (2, 2, 3)
    # |1/(jw+1)| = 1/sqrt(1 + w^2)
    np.testing.assert_allclose(
        r.magnitude[0, 0], 1 / np.sqrt(1 + w**2), rtol=1e-6)
    # |2/(jw+2)| = 2/sqrt(4 + w^2)
    np.testing.assert_allclose(
        r.magnitude[1, 1], 2 / np.sqrt(4 + w**2), rtol=1e-6)
    np.testing.assert_allclose(r.phase[0, 0], -np.arctan(w), rtol=1e-6)
    np.testing.assert_allclose(r.phase[1, 1], -np.arctan(w / 2), rtol=1e-6)
    # off-diagonal channels are identically zero
    assert np.all(r.magnitude[0, 1] == 0)
    assert np.all(r.magnitude[1, 0] == 0)


def test_mimo_output_input_indexing():
    # static gain, 2 outputs, 3 inputs, with one stable state not connected
    D = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    sys = control.ss([[-1.0]], [[0.0, 0.0, 0.0]], [[0.0], [0.0]], D)
    r = frequency_response(sys, [0.1, 1.0, 10.0])
    assert r.magnitude.shape == (2, 3, 3)
    # G(jw) = D at every frequency
    np.testing.assert_allclose(
        r.magnitude, np.repeat(np.array(D)[:, :, None], 3, axis=2),
        rtol=1e-6)


def test_siso_squeeze_false():
    r = frequency_response(lowpass(), [0.1, 1.0, 10.0], squeeze=False)
    assert r.magnitude.shape == (1, 1, 3)
    assert r.phase.shape == (1, 1, 3)


def test_siso_squeeze_true():
    r = frequency_response(lowpass(), [0.1, 1.0, 10.0], squeeze=True)
    assert r.magnitude.shape == (3,)
    assert r.phase.shape == (3,)


def test_single_output_squeeze_true():
    # 1 output, 2 inputs: G = [1/(s+1), 3/(s+1)]
    sys = control.ss([[-1.0]], [[1.0, 3.0]], [[1.0]], [[0.0, 0.0]])
    r = frequency_response(sys, [0.1, 1.0, 10.0], squeeze=True)
    assert r.magnitude.shape == (2, 3)
    w = np.array([0.1, 1.0, 10.0])
    # second channel is 3/sqrt(1 + w^2)
    np.testing.assert_allclose(
        r.magnitude[1], 3 / np.sqrt(1 + w**2), rtol=1e-6)


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain_transfer_function(gain):
    sys = control.tf([gain], [1.0, 1.0])
    w = [0.5, 1.0, 2.0]
    # gain / sqrt(1 + w^2)
    mag = [gain / np.sqrt(1.25), gain / np.sqrt(2), gain / np.sqrt(5)]
    phase = [-np.arctan(0.5), -np.pi / 4, -np.arctan(2.0)]
    check(frequency_response(sys, w), mag, phase, w)


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain_state_space(gain):
    sys = control.ss([[-1.0]], [[1.0]], [[gain]], [[0.0]])
    w = [0.5, 1.0, 2.0]
    # gain / sqrt(1 + w^2)
    mag = [gain / np.sqrt(1.25), gain / np.sqrt(2), gain / np.sqrt(5)]
    phase = [-np.arctan(0.5), -np.pi / 4, -np.arctan(2.0)]
    check(frequency_response(sys, w), mag, phase, w)


@pytest.mark.parametrize("a", [1e-12, 1e12])
def test_extreme_time_scale(a):
    # G = a/(s + a), evaluated at multiples of the corner frequency
    sys = control.tf([a], [1.0, a])
    w = [0.5 * a, a, 2 * a]
    # a/|j k a + a| = 1/sqrt(1 + k^2)
    mag = [1 / np.sqrt(1.25), 1 / np.sqrt(2), 1 / np.sqrt(5)]
    phase = [-np.arctan(0.5), -np.pi / 4, -np.arctan(2.0)]
    check(frequency_response(sys, w), mag, phase, w)


def test_very_small_response_at_low_frequency():
    # G = s/(s+1)
    sys = control.tf([1.0, 0.0], [1.0, 1.0])
    w = [1e-12, 2e-12, 4e-12]
    # w/sqrt(1 + w^2) = w to double precision
    # phase = pi/2 - atan(w)
    phase = [np.pi / 2 - x for x in w]
    check(frequency_response(sys, w), w, phase, w)


def test_very_large_response_of_integrator():
    sys = control.tf([1.0], [1.0, 0.0])
    w = [1e-12, 2e-12, 4e-12]
    # 1/w = 1e12, 5e11, 2.5e11; phase -pi/2
    check(frequency_response(sys, w),
          [1e12, 5e11, 2.5e11], [-np.pi / 2] * 3, w)


def test_very_small_response_at_high_frequency():
    w = [1e12, 2e12, 4e12]
    # 1/sqrt(1 + w^2) = 1/w to double precision
    mag = [1e-12, 5e-13, 2.5e-13]
    # -atan(w) = -(pi/2 - 1/w)
    phase = [-(np.pi / 2 - 1 / x) for x in w]
    check(frequency_response(lowpass(), w), mag, phase, w)


def test_two_element_list_equals_omega_limits():
    a = frequency_response(lowpass(), [0.1, 10.0], omega_num=20)
    b = frequency_response(lowpass(), omega_limits=[0.1, 10.0], omega_num=20)
    assert len(a.omega) == 20
    np.testing.assert_allclose(a.omega, b.omega, rtol=1e-12)
    np.testing.assert_allclose(a.magnitude, b.magnitude, rtol=1e-12)


def test_omega_limits_and_num():
    r = frequency_response(lowpass(), omega_limits=[0.1, 10.0], omega_num=25)
    w = r.omega
    assert len(w) == 25
    assert np.all(np.diff(w) > 0)
    assert w[0] >= 0.1 * (1 - 1e-12)
    assert w[-1] <= 10.0 * (1 + 1e-12)
    np.testing.assert_allclose(r.magnitude, 1 / np.sqrt(1 + w**2), rtol=1e-6)


def test_omega_overrides_limits_and_num():
    w = [0.1, 1.0, 10.0]
    r = frequency_response(
        lowpass(), w, omega_limits=[100.0, 1000.0], omega_num=50)
    np.testing.assert_allclose(r.omega, w, rtol=1e-12)


def test_automatic_frequencies_match_formula():
    r = frequency_response(lowpass())
    w = r.omega
    assert np.all(np.diff(w) > 0)
    np.testing.assert_allclose(r.magnitude, 1 / np.sqrt(1 + w**2), rtol=1e-6)
    np.testing.assert_allclose(r.phase, -np.arctan(w), rtol=1e-6)


def test_hz_limits_are_full_decades_in_hz():
    r = frequency_response(lowpass(), Hz=True)
    for end in (r.omega[0], r.omega[-1]):
        f = end / (2 * np.pi)  # rad/s -> Hz
        np.testing.assert_allclose(f, 10.0 ** np.round(np.log10(f)), rtol=1e-6)
    # omega is still in rad/s
    np.testing.assert_allclose(
        r.magnitude, 1 / np.sqrt(1 + r.omega**2), rtol=1e-6)


def test_list_of_systems():
    other = control.tf([10.0], [1.0, 10.0])
    w = np.array([0.1, 1.0, 10.0])
    r = frequency_response([lowpass(), other], w)
    assert len(r) == 2
    np.testing.assert_allclose(r[0].magnitude, 1 / np.sqrt(1 + w**2),
                               rtol=1e-6)
    # 10/sqrt(100 + w^2)
    np.testing.assert_allclose(r[1].magnitude, 10 / np.sqrt(100 + w**2),
                               rtol=1e-6)


def test_list_of_systems_common_frequencies():
    r = frequency_response([lowpass(), control.tf([100.0], [1.0, 100.0])])
    np.testing.assert_allclose(r[0].omega, r[1].omega, rtol=1e-12)


def test_second_call_with_new_frequencies():
    sys = lowpass()
    frequency_response(sys, [0.1, 1.0, 10.0])
    r = frequency_response(sys, [2.0, 3.0, 4.0])
    # 1/sqrt(5), 1/sqrt(10), 1/sqrt(17)
    check(r, [1 / np.sqrt(5), 1 / np.sqrt(10), 1 / np.sqrt(17)],
          [-np.arctan(2.0), -np.arctan(3.0), -np.arctan(4.0)],
          [2.0, 3.0, 4.0])


def test_second_call_with_new_squeeze():
    sys = lowpass()
    w = [0.1, 1.0, 10.0]
    first = frequency_response(sys, w, squeeze=False)
    second = frequency_response(sys, w, squeeze=True)
    assert first.magnitude.shape == (1, 1, 3)
    assert second.magnitude.shape == (3,)


def test_second_call_after_changing_squeeze_default(monkeypatch):
    sys = lowpass()
    w = [0.1, 1.0, 10.0]
    key = 'control.squeeze_frequency_response'
    monkeypatch.setitem(control.config.defaults, key, False)
    assert frequency_response(sys, w).magnitude.shape == (1, 1, 3)
    monkeypatch.setitem(control.config.defaults, key, True)
    assert frequency_response(sys, w).magnitude.shape == (3,)


def test_second_call_after_changing_sample_default(monkeypatch):
    sys = lowpass()
    key = 'freqplot.number_of_samples'
    monkeypatch.setitem(control.config.defaults, key, 17)
    assert len(frequency_response(sys, omega_limits=[0.1, 10.0]).omega) == 17
    monkeypatch.setitem(control.config.defaults, key, 31)
    assert len(frequency_response(sys, omega_limits=[0.1, 10.0]).omega) == 31


# LOOKS WRONG: `omega` is described as the frequencies to evaluate (list, tuple, array or scalar), but a two-element list is also said to mean `omega_limits`; I would expect limits to be given only by `omega_limits`, since otherwise exactly two frequencies cannot be requested as a list.
# LOOKS WRONG: a non-SISO magnitude is called "3D" and also indexed by frequency only "if omega is array_like"; I would expect 2D (output, input) for a scalar omega, because there is then no frequency index.

# NOT SETTLED: does a two-element tuple or array for `omega` mean limits, as a two-element list does, or two evaluation frequencies?
# NOT SETTLED: for a SISO system with scalar `omega` and default `squeeze`, should magnitude and phase be 0-d or length-1 1D arrays?
