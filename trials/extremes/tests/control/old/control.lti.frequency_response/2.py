import numpy as np
import pytest

import control as ct
from control.lti import frequency_response


def first_order():
    # G(s) = 1 / (s + 1)
    return ct.tf([1], [1, 1])


def mimo_2x2():
    # A=-1, B=[1 2], C=[1; 3], D=0  ->  G(s) = [[1, 2], [3, 6]] / (s + 1)
    return ct.ss([[-1]], [[1, 2]], [[1], [3]], [[0, 0], [0, 0]])


def test_siso_magnitude_phase_omega_values():
    r = frequency_response(first_order(), [0.1, 1.0, 10.0])
    # |G| = 1/sqrt(1 + w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    np.testing.assert_allclose(
        r.magnitude, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])
    # arg G = -atan(w): -atan(0.1), -pi/4, -atan(10)
    np.testing.assert_allclose(
        r.phase, [-np.arctan(0.1), -np.pi / 4, -np.arctan(10)])
    np.testing.assert_allclose(r.omega, [0.1, 1.0, 10.0])


def test_returns_frequency_response_data():
    r = frequency_response(first_order(), [0.1, 1.0, 10.0])
    assert isinstance(r, ct.FrequencyResponseData)


def test_tuple_unpacking_order():
    mag, phase, omega = frequency_response(first_order(), [0.5, 1.0, 2.0])
    # |G| = 1/sqrt(1 + w^2): 1/sqrt(1.25), 1/sqrt(2), 1/sqrt(5)
    np.testing.assert_allclose(
        mag, [1 / np.sqrt(1.25), 1 / np.sqrt(2), 1 / np.sqrt(5)])
    # arg G = -atan(w)
    np.testing.assert_allclose(
        phase, [-np.arctan(0.5), -np.pi / 4, -np.arctan(2)])
    np.testing.assert_allclose(omega, [0.5, 1.0, 2.0])


def test_state_space_docstring_system_values():
    G = ct.ss([[-1, -2], [3, -4]], [[5], [7]], [[6, 8]], [[9]])
    mag, phase, omega = frequency_response(G, [0.1, 1.0, 10.0])
    # det(sI - A) = (s+1)(s+4) + 6 = s^2 + 5s + 10
    # C adj(sI - A) B = 6(5s + 6) + 8(7s + 22) = 86s + 212
    # G = (9s^2 + 131s + 302) / (s^2 + 5s + 10)
    expected = np.array([
        (301.91 + 13.1j) / (9.99 + 0.5j),    # s = 0.1j
        (293 + 131j) / (9 + 5j),             # s = 1j
        (-598 + 1310j) / (-90 + 50j),        # s = 10j
    ])
    np.testing.assert_allclose(mag, np.abs(expected))
    np.testing.assert_allclose(phase, np.angle(expected))


def test_phase_is_wrapped_radians():
    sys = ct.tf([1], [1, 3, 3, 1])  # 1 / (s + 1)^3
    r = frequency_response(sys, [0.1, 1.0, 10.0])
    # unwrapped phase = -3 atan(w); at w=10 it is -4.413, wrapped +2pi = 1.870
    np.testing.assert_allclose(
        r.phase,
        [-3 * np.arctan(0.1), -3 * np.pi / 4, 2 * np.pi - 3 * np.arctan(10)])


def test_unsorted_omega_is_sorted_before_evaluation():
    r = frequency_response(first_order(), [10.0, 0.1, 1.0])
    np.testing.assert_allclose(r.omega, [0.1, 1.0, 10.0])
    # 1/sqrt(1 + w^2) in sorted order
    np.testing.assert_allclose(
        r.magnitude, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])


@pytest.mark.parametrize("omega", [
    (0.1, 1.0, 10.0),
    np.array([0.1, 1.0, 10.0]),
])
def test_omega_array_like_types(omega):
    r = frequency_response(first_order(), omega)
    np.testing.assert_allclose(r.omega, [0.1, 1.0, 10.0])
    # 1/sqrt(1 + w^2)
    np.testing.assert_allclose(
        r.magnitude, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])


def test_scalar_omega_values():
    r = frequency_response(first_order(), 1.0)
    # G(j) = 1/(1 + j): magnitude 1/sqrt(2), phase -pi/4
    np.testing.assert_allclose(np.ravel(r.magnitude), [1 / np.sqrt(2)])
    np.testing.assert_allclose(np.ravel(r.phase), [-np.pi / 4])
    np.testing.assert_allclose(np.ravel(r.omega), [1.0])


def test_discrete_time_evaluated_on_unit_circle():
    dt = 0.1
    sys = ct.tf([1], [1, -0.5], dt)  # 1 / (z - 0.5)
    # w*dt = pi/2 and pi/3
    r = frequency_response(sys, [10 * np.pi / 3, 5 * np.pi, 20 * np.pi / 3])
    # z = exp(j pi/3), exp(j pi/2), exp(j 2pi/3)
    # z - 0.5 = j sqrt(3)/2, -0.5 + j, -1 + j sqrt(3)/2
    expected = 1 / np.array(
        [1j * np.sqrt(3) / 2, -0.5 + 1j, -1 + 1j * np.sqrt(3) / 2])
    np.testing.assert_allclose(r.magnitude, np.abs(expected))
    np.testing.assert_allclose(r.phase, np.angle(expected))


def test_mimo_indexed_output_input_frequency():
    r = frequency_response(mimo_2x2(), [0.5, 1.0, 2.0])
    assert r.magnitude.shape == (2, 2, 3)
    assert r.phase.shape == (2, 2, 3)
    w = np.array([0.5, 1.0, 2.0])
    gain = np.array([[1, 2], [3, 6]])
    # |G_pm| = gain_pm / sqrt(1 + w^2); arg = -atan(w)
    np.testing.assert_allclose(
        r.magnitude, gain[:, :, None] / np.sqrt(1 + w**2))
    np.testing.assert_allclose(
        r.phase, np.broadcast_to(-np.arctan(w), (2, 2, 3)))


def test_siso_default_is_1d():
    r = frequency_response(first_order(), [0.1, 1.0, 10.0])
    assert r.magnitude.shape == (3,)
    assert r.phase.shape == (3,)


def test_siso_squeeze_true_is_1d():
    r = frequency_response(first_order(), [0.1, 1.0, 10.0], squeeze=True)
    assert r.magnitude.shape == (3,)
    assert r.phase.shape == (3,)


def test_siso_squeeze_false_is_3d():
    r = frequency_response(first_order(), [0.1, 1.0, 10.0], squeeze=False)
    assert r.magnitude.shape == (1, 1, 3)
    assert r.phase.shape == (1, 1, 3)


def test_miso_default_keeps_all_axes():
    sys = ct.ss([[-1]], [[1, 2]], [[1]], [[0, 0]])
    r = frequency_response(sys, [0.1, 1.0, 10.0])
    assert r.magnitude.shape == (1, 2, 3)
    assert r.phase.shape == (1, 2, 3)


def test_miso_squeeze_true_removes_output_axis():
    sys = ct.ss([[-1]], [[1, 2]], [[1]], [[0, 0]])
    r = frequency_response(sys, [0.5, 1.0, 2.0], squeeze=True)
    assert r.magnitude.shape == (2, 3)
    assert r.phase.shape == (2, 3)
    w = np.array([0.5, 1.0, 2.0])
    # input 0: 1/sqrt(1 + w^2); input 1: 2/sqrt(1 + w^2)
    np.testing.assert_allclose(
        r.magnitude, np.array([[1], [2]]) / np.sqrt(1 + w**2))


def test_list_of_systems():
    result = frequency_response(
        [first_order(), ct.tf([2], [1, 2])], [1.0, 2.0, 4.0])
    assert type(result).__name__ == "FrequencyResponseList"
    assert len(result) == 2
    # 1/sqrt(1 + w^2): 1/sqrt(2), 1/sqrt(5), 1/sqrt(17)
    np.testing.assert_allclose(
        result[0].magnitude, [1 / np.sqrt(2), 1 / np.sqrt(5), 1 / np.sqrt(17)])
    # 2/sqrt(4 + w^2): 2/sqrt(5), 2/sqrt(8), 2/sqrt(20)
    np.testing.assert_allclose(
        result[1].magnitude, [2 / np.sqrt(5), 2 / np.sqrt(8), 2 / np.sqrt(20)])


def test_list_of_systems_gets_common_omega():
    result = frequency_response([first_order(), ct.tf([100], [1, 100])])
    np.testing.assert_allclose(result[0].omega, result[1].omega)


def test_omega_num_and_limits():
    r = frequency_response(
        first_order(), omega_limits=[0.5, 50.0], omega_num=17)
    assert len(r.omega) == 17
    assert len(r.magnitude) == 17
    assert np.all(np.diff(r.omega) > 0)
    assert r.omega[0] >= 0.5 * (1 - 1e-9)
    assert r.omega[-1] <= 50.0 * (1 + 1e-9)
    # |G| = 1/sqrt(1 + w^2) at whatever frequencies were chosen
    np.testing.assert_allclose(r.magnitude, 1 / np.sqrt(1 + r.omega**2))


def test_default_number_of_samples():
    r = frequency_response(first_order(), omega_limits=[0.1, 10.0])
    assert len(r.omega) == ct.config.defaults["freqplot.number_of_samples"]


def test_two_element_omega_list_equals_omega_limits():
    a = frequency_response(first_order(), [0.5, 50.0])
    b = frequency_response(first_order(), omega_limits=[0.5, 50.0])
    np.testing.assert_allclose(a.omega, b.omega)
    np.testing.assert_allclose(a.magnitude, b.magnitude)


def test_limits_and_num_ignored_when_omega_given():
    r = frequency_response(
        first_order(), [0.1, 1.0, 10.0], omega_limits=[100.0, 1000.0],
        omega_num=25)
    np.testing.assert_allclose(r.omega, [0.1, 1.0, 10.0])


def test_hz_does_not_change_units_of_given_omega():
    r = frequency_response(first_order(), [0.1, 1.0, 10.0], Hz=True)
    np.testing.assert_allclose(r.omega, [0.1, 1.0, 10.0])
    # 1/sqrt(1 + w^2), w in rad/s
    np.testing.assert_allclose(
        r.magnitude, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])


@pytest.mark.parametrize("Hz, unit", [(True, 2 * np.pi), (False, 1.0)])
def test_automatic_limits_are_full_decades(Hz, unit):
    r = frequency_response(first_order(), Hz=Hz)
    # omega is in rad/s; divide by 2 pi to get Hz; log10 of a decade is integer
    decades = np.log10(np.array([r.omega[0], r.omega[-1]]) / unit)
    np.testing.assert_allclose(decades, np.round(decades), atol=1e-9)


# LOOKS WRONG: a two-element `omega` list is treated as `omega_limits`, but `omega` is also "a list ... of frequencies"; I would expect two listed frequencies to be evaluated as given, since otherwise a user asking for two points silently gets a whole range.
# LOOKS WRONG: "SISO and squeeze is not True" gives 1D, but "not SISO or squeeze is False" gives 3D; a SISO system with squeeze=False satisfies both, so the first condition should read "squeeze is not False".
# LOOKS WRONG: the array is called "3D" while the frequency index exists only "if omega is array_like"; for scalar omega I would expect it to be described as 2D (output, input).

# NOT SETTLED: the equivalence with `omega_limits` is stated only for a two-element list; should a two-element tuple or numpy array be read as limits or as two frequencies?
# NOT SETTLED: for a SISO system with scalar `omega` and default `squeeze`, should magnitude and phase be a scalar or a length-1 1D array?
