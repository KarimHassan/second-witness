import numpy as np
import pytest

from skrf.network import s2s_active


def test_two_port_equal_excitation():
    s = np.array([[[0.1, 0.2], [0.3, 0.4]]], dtype=complex)
    a = np.array([1, 1], dtype=complex)
    # m=1: (0.1*1 + 0.2*1) / 1 = 0.3
    # m=2: (0.3*1 + 0.4*1) / 1 = 0.7
    expected = np.array([[0.3, 0.7]], dtype=complex)
    np.testing.assert_allclose(s2s_active(s, a), expected)


def test_two_port_unequal_amplitude():
    s = np.array([[[0.1, 0.2], [0.3, 0.4]]], dtype=complex)
    a = np.array([1, 2], dtype=complex)
    # m=1: (0.1*1 + 0.2*2) / 1 = 0.5
    # m=2: (0.3*1 + 0.4*2) / 2 = 1.1 / 2 = 0.55
    expected = np.array([[0.5, 0.55]], dtype=complex)
    np.testing.assert_allclose(s2s_active(s, a), expected)


def test_two_port_quadrature_phase():
    s = np.array([[[0.1, 0.2], [0.3, 0.4]]], dtype=complex)
    a = np.array([1, 1j])
    # m=1: (0.1*1 + 0.2*1j) / 1 = 0.1 + 0.2j
    # m=2: (0.3*1 + 0.4*1j) / 1j = 0.4 - 0.3j
    expected = np.array([[0.1 + 0.2j, 0.4 - 0.3j]])
    np.testing.assert_allclose(s2s_active(s, a), expected)


def test_complex_s_parameters():
    s = np.array([[[0.1j, 0.2], [0.3, -0.4j]]])
    a = np.array([2, 1j])
    # m=1: (0.1j*2 + 0.2*1j) / 2 = 0.4j / 2 = 0.2j
    # m=2: (0.3*2 + (-0.4j)*1j) / 1j = (0.6 + 0.4) / 1j = -1j
    expected = np.array([[0.2j, -1j]])
    np.testing.assert_allclose(s2s_active(s, a), expected)


def test_three_port_non_reciprocal():
    s = np.array(
        [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]], dtype=complex
    )
    a = np.array([1, -1, 2], dtype=complex)
    # m=1: (0.1*1 + 0.2*(-1) + 0.3*2) / 1 = 0.5
    # m=2: (0.4*1 + 0.5*(-1) + 0.6*2) / (-1) = -1.1
    # m=3: (0.7*1 + 0.8*(-1) + 0.9*2) / 2 = 1.7 / 2 = 0.85
    expected = np.array([[0.5, -1.1, 0.85]], dtype=complex)
    np.testing.assert_allclose(s2s_active(s, a), expected)


def test_multiple_frequencies_are_independent():
    s = np.array(
        [
            [[0.1, 0.2], [0.3, 0.4]],
            [[0.5, 0.1], [0.2, 0.3]],
            [[0.0, 1.0], [0.5, 0.0]],
        ],
        dtype=complex,
    )
    a = np.array([1, 2], dtype=complex)
    # f0: (0.1 + 0.2*2)/1 = 0.5 ; (0.3 + 0.4*2)/2 = 0.55
    # f1: (0.5 + 0.1*2)/1 = 0.7 ; (0.2 + 0.3*2)/2 = 0.4
    # f2: (0.0 + 1.0*2)/1 = 2.0 ; (0.5 + 0.0*2)/2 = 0.25
    expected = np.array([[0.5, 0.55], [0.7, 0.4], [2.0, 0.25]], dtype=complex)
    result = s2s_active(s, a)
    assert result.shape == (3, 2)
    np.testing.assert_allclose(result, expected)


def test_one_port_equals_s11():
    s = np.array([[[0.3 + 0.4j]], [[-0.2j]]])
    a = np.array([2 - 3j])
    # m=1: s11 * a1 / a1 = s11
    expected = np.array([[0.3 + 0.4j], [-0.2j]])
    np.testing.assert_allclose(s2s_active(s, a), expected)


def test_uncoupled_ports_return_diagonal():
    s = np.diag([0.1, 0.2j, -0.3])[np.newaxis, :, :]
    a = np.array([1, 3j, -2 + 1j])
    # off-diagonal terms are 0, so active_m = s_mm * a_m / a_m = s_mm
    expected = np.array([[0.1, 0.2j, -0.3]])
    np.testing.assert_allclose(s2s_active(s, a), expected, atol=1e-15)


def test_invariant_to_common_complex_scaling():
    s = np.array([[[0.1, 0.2], [0.3, 0.4]]], dtype=complex)
    a = np.array([1, 2], dtype=complex)
    # common factor c cancels between numerator and denominator:
    # m=1: 0.5 ; m=2: 0.55
    expected = np.array([[0.5, 0.55]], dtype=complex)
    np.testing.assert_allclose(s2s_active(s, (3 - 4j) * a), expected)


@pytest.mark.parametrize("nfreqs,nports", [(1, 4), (5, 3), (4, 4), (2, 6)])
def test_matches_elementwise_definition(nfreqs, nports):
    rng = np.random.default_rng(1234)
    shape = (nfreqs, nports, nports)
    s = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    a = rng.normal(size=nports) + 1j * rng.normal(size=nports)
    expected = np.zeros((nfreqs, nports), dtype=complex)
    for f in range(nfreqs):
        for m in range(nports):
            # active_m = sum_i(s_mi * a_i) / a_m
            expected[f, m] = sum(s[f, m, i] * a[i] for i in range(nports)) / a[m]
    result = s2s_active(s, a)
    assert result.shape == (nfreqs, nports)
    np.testing.assert_allclose(result, expected)


def test_inputs_are_not_modified():
    s = np.array([[[0.1, 0.2], [0.3, 0.4]]], dtype=complex)
    a = np.array([1, 2j])
    s_before = s.copy()
    a_before = a.copy()
    s2s_active(s, a)
    np.testing.assert_array_equal(s, s_before)
    np.testing.assert_array_equal(a, a_before)


# LOOKS WRONG: the docstring holding the equation is shown as a non-raw string, I would expect r""" because "\r" in "\right)" is read as a carriage return and corrupts the rendered formula.
