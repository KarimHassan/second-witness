import numpy as np
import pytest

from skrf.network import inv


def _two_port(s11, s12, s21, s22):
    return np.array([[[s11, s12], [s21, s22]]], dtype=complex)


def _cascade_2port(a, b):
    # Port 2 of a is connected to port 1 of b (signal-flow graph reduction).
    a11, a12, a21, a22 = a[:, 0, 0], a[:, 0, 1], a[:, 1, 0], a[:, 1, 1]
    b11, b12, b21, b22 = b[:, 0, 0], b[:, 0, 1], b[:, 1, 0], b[:, 1, 1]
    d = 1 - a22 * b11
    out = np.empty_like(a)
    out[:, 0, 0] = a11 + a12 * b11 * a21 / d
    out[:, 0, 1] = a12 * b12 / d
    out[:, 1, 0] = b21 * a21 / d
    out[:, 1, 1] = b22 + b21 * a22 * b12 / d
    return out


def _general_2ports():
    return np.array(
        [
            [[0.1 + 0.2j, 0.5 - 0.1j], [0.8 + 0.3j, 0.2 - 0.4j]],
            [[-0.3j, 0.9], [0.7j, 0.15]],
            [[0.4, 0.2 + 0.6j], [1.5 - 0.5j, -0.25 + 0.1j]],
        ],
        dtype=complex,
    )


def _random_2n_port(nfreq, n, seed):
    rng = np.random.default_rng(seed)
    shape = (nfreq, 2 * n, 2 * n)
    s = 0.1 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    s[:, :n, n:] += np.eye(n)
    s[:, n:, :n] += np.eye(n)
    return s


def test_ideal_thru_is_its_own_inverse():
    s = _two_port(0, 1, 1, 0)
    # T of a thru is the identity, and its inverse is the identity (a thru)
    expected = _two_port(0, 1, 1, 0)
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


def test_matched_attenuator_becomes_matched_gain():
    s = _two_port(0, 0.5, 0.5, 0)
    # the cascade transmission must be 1, so 0.5 * x = 1 and x = 2
    expected = _two_port(0, 2, 2, 0)
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


def test_matched_line_phase_is_negated():
    theta = np.array([0.1, 1.0, 2.5])
    s = np.zeros((3, 2, 2), dtype=complex)
    s[:, 0, 1] = s[:, 1, 0] = np.exp(-1j * theta)
    # exp(-j*theta) * x = 1, so x = exp(+j*theta)
    expected = np.zeros((3, 2, 2), dtype=complex)
    expected[:, 0, 1] = expected[:, 1, 0] = np.exp(1j * theta)
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


def test_non_reciprocal_matched_two_port():
    s = _two_port(0, 0.5, 2, 0)
    # forward: 2 * x21 = 1, so x21 = 0.5; reverse: 0.5 * x12 = 1, so x12 = 2
    expected = _two_port(0, 2, 0.5, 0)
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


def test_series_resistor_becomes_negative_resistor():
    # series Z in Z0=50: S11 = Z/(Z+100), S21 = 100/(Z+100); Z = 50
    s = _two_port(1 / 3, 2 / 3, 2 / 3, 1 / 3)
    # inverse is series -50: S11 = -50/(-50+100) = -1, S21 = 100/50 = 2
    expected = _two_port(-1, 2, 2, -1)
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


def test_general_real_two_port():
    s = _two_port(0.1, 0.5, 0.8, 0.2)
    # T = (1/S21) [[-det, S11], [-S22, 1]], then invert and convert back:
    # inv = [[S11, -S21], [-S12, S22]] / det
    # det = 0.1*0.2 - 0.5*0.8 = -0.38
    expected = _two_port(
        0.1 / -0.38,  # S11/det
        -0.8 / -0.38,  # -S21/det
        -0.5 / -0.38,  # -S12/det
        0.2 / -0.38,  # S22/det
    )
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


def test_general_complex_two_port():
    s = _two_port(0.1j, 0.5, 0.25j, 0.2)
    # det = (0.1j)(0.2) - (0.5)(0.25j) = 0.02j - 0.125j = -0.105j
    det = -0.105j
    expected = _two_port(
        0.1j / det,  # S11/det
        -0.25j / det,  # -S21/det
        -0.5 / det,  # -S12/det
        0.2 / det,  # S22/det
    )
    np.testing.assert_allclose(inv(s), expected, atol=1e-12)


@pytest.mark.parametrize("inverse_first", [True, False])
def test_cascade_with_inverse_is_thru(inverse_first):
    s = _general_2ports()
    s_inv = inv(s)
    if inverse_first:
        result = _cascade_2port(s_inv, s)
    else:
        result = _cascade_2port(s, s_inv)
    # unity T matrix corresponds to S = [[0, 1], [1, 0]] at every frequency
    expected = np.tile(np.array([[0, 1], [1, 0]], dtype=complex), (3, 1, 1))
    np.testing.assert_allclose(result, expected, atol=1e-10)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_output_shape_matches_input(n):
    s = _random_2n_port(4, n, seed=n)
    assert inv(s).shape == (4, 2 * n, 2 * n)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_applying_inv_twice_returns_original(n):
    s = _random_2n_port(5, n, seed=10 + n)
    # t2s((T^-1)^-1) = t2s(T) = s
    np.testing.assert_allclose(inv(inv(s)), s, atol=1e-9)


@pytest.mark.parametrize("n", [1, 2])
def test_each_frequency_is_independent(n):
    s = _random_2n_port(4, n, seed=20 + n)
    # the definition applies per frequency point
    expected = np.concatenate([inv(s[i : i + 1]) for i in range(4)])
    np.testing.assert_allclose(inv(s), expected, atol=1e-10)


# NOT SETTLED: port ordering for 2n-ports with n > 1 is not stated; are ports 0..n-1 one side and n..2n-1 the other, matched in order, or are they arranged differently?
