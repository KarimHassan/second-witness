import numpy as np
import pytest

from skrf.network import s2y_active

# Basis for the expected values:
#   b = S a                                  (meaning of S-parameters)
#   active(s)_m = b_m / a_m                  (reflection at port m under excitation a)
#   y_m = (1/z0_m) * (1 - act_s_m) / (1 + act_s_m)   (documented formula)

S2 = np.array([[[0.1, 0.2], [0.3, 0.4]]], dtype=complex)


def check(actual, expected):
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)


def test_one_port_real_reflection():
    s = np.array([[[0.5]]], dtype=complex)
    # (1/50) * (1 - 0.5) / (1 + 0.5) = 0.02 / 3 = 1/150
    check(s2y_active(s, 50, np.array([1.0 + 0j])), [[1 / 150]])


def test_one_port_complex_reflection():
    s = np.array([[[0.5j]]])
    # (1 - 0.5j) / (1 + 0.5j) = (0.75 - 1j) / 1.25 = 0.6 - 0.8j
    # (0.6 - 0.8j) / 50 = 0.012 - 0.016j
    check(s2y_active(s, 50, np.array([1.0 + 0j])), [[0.012 - 0.016j]])


def test_matched_uncoupled_ports_give_reference_admittance():
    s = np.zeros((2, 3, 3), dtype=complex)
    # act_s = 0, so y = 1/50 = 0.02 at every frequency and port
    check(s2y_active(s, 50, np.ones(3, dtype=complex)), np.full((2, 3), 0.02))


def test_coupled_two_port_equal_excitation():
    a = np.array([1, 1], dtype=complex)
    # act_s1 = 0.1 + 0.2 = 0.3; y1 = (0.7 / 1.3) / 50 = 7/650
    # act_s2 = 0.3 + 0.4 = 0.7; y2 = (0.3 / 1.7) / 50 = 3/850
    check(s2y_active(S2, 50, a), [[7 / 650, 3 / 850]])


def test_coupled_two_port_unequal_amplitudes():
    a = np.array([2, 1], dtype=complex)
    # act_s1 = 0.1 + 0.2 * (1/2) = 0.2; y1 = (0.8 / 1.2) / 50 = 1/75
    # act_s2 = 0.3 * (2/1) + 0.4 = 1.0; y2 = (0 / 2) / 50 = 0
    check(s2y_active(S2, 50, a), [[1 / 75, 0]])


def test_coupled_two_port_phased_excitation():
    a = np.array([1, 1j])
    # act_s1 = 0.1 + 0.2 * 1j = 0.1 + 0.2j
    # y1 = (0.9 - 0.2j) / (1.1 + 0.2j) / 50 = (0.95 - 0.4j) / 1.25 / 50
    #    = 0.0152 - 0.0064j
    # act_s2 = 0.3 / 1j + 0.4 = 0.4 - 0.3j
    # y2 = (0.6 + 0.3j) / (1.4 - 0.3j) / 50 = (0.75 + 0.6j) / 2.05 / 50
    #    = (0.75 + 0.6j) / 102.5
    check(s2y_active(S2, 50, a), [[0.0152 - 0.0064j, (0.75 + 0.6j) / 102.5]])


@pytest.mark.parametrize("scale", [10.0, -3.0, 2j, 0.5 - 0.5j])
def test_common_scaling_of_excitation_has_no_effect(scale):
    a = scale * np.array([1, 1], dtype=complex)
    # the common factor cancels in b_m / a_m, leaving 7/650 and 3/850
    check(s2y_active(S2, 50, a), [[7 / 650, 3 / 850]])


def test_per_port_reference_impedance():
    a = np.array([1, 1], dtype=complex)
    z0 = np.array([50, 75])
    # y1 = (0.7 / 1.3) / 50 = 7/650
    # y2 = (0.3 / 1.7) / 75 = 3 / (17 * 75) = 1/425
    check(s2y_active(S2, z0, a), [[7 / 650, 1 / 425]])


def test_multiple_frequencies_are_independent():
    s = np.array(
        [
            [[0.1, 0.2], [0.3, 0.4]],
            [[0.0, 0.5], [0.5, 0.0]],
            [[0.2, 0.0], [0.0, -0.2]],
        ],
        dtype=complex,
    )
    a = np.array([1, 1], dtype=complex)
    expected = [
        # act_s = 0.3, 0.7
        [7 / 650, 3 / 850],
        # act_s = 0.5, 0.5: (0.5 / 1.5) / 50 = 1/150
        [1 / 150, 1 / 150],
        # act_s = 0.2: (0.8 / 1.2) / 50 = 1/75
        # act_s = -0.2: (1.2 / 0.8) / 50 = 0.03
        [1 / 75, 0.03],
    ]
    check(s2y_active(s, 50, a), expected)


def test_frequency_and_port_dependent_reference_impedance():
    s = np.zeros((3, 2, 2), dtype=complex)
    z0 = np.array([[10, 20], [25, 40], [50, 100]])
    a = np.array([1, 1], dtype=complex)
    # act_s = 0, so y = 1/z0 element by element
    expected = [[0.1, 0.05], [0.04, 0.025], [0.02, 0.01]]
    check(s2y_active(s, z0, a), expected)


# LOOKS WRONG: y = y0 (1 - s)/(1 + s) is stated for complex port impedances, but for power waves I would expect y = (1 - s)/(conj(z0) + s z0), which reduces to the stated form only when z0 is real.
