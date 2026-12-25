import numpy as np
import pytest

from skrf.network import Network, one_port_2_two_port

# Reading of the documentation used here: the one-port is the reflection
# coefficient s of a two-port that is symmetric (S11 = S22), reciprocal
# (S12 = S21) and lossless (S^H S = I). Therefore:
#   S11 = S22 = s
#   |S21|^2 = 1 - |s|^2
#   conj(S11)*S12 + conj(S21)*S22 = 0  ->  S21 = +/- j*(s/|s|)*sqrt(1 - |s|^2)
# The sign is not fixed by these conditions, so only S21**2 is compared.

FREQ_HZ = np.array([1e9, 2e9, 3e9])

SAMPLES = np.array([
    0.6,
    -0.8,
    0.6j,
    -0.6j,
    0.3 + 0.4j,
    0.3 - 0.4j,
    -0.3 + 0.4j,
    -0.3 - 0.4j,
])


def make_one_port(values, z0=50):
    values = np.asarray(values, dtype=complex)
    f = 1e9 * np.arange(1, len(values) + 1)
    return Network(f=f, f_unit="hz", s=values.reshape(-1, 1, 1), z0=z0)


def test_result_is_a_two_port_network():
    result = one_port_2_two_port(make_one_port([0.6, 0.3 + 0.4j, -0.8]))

    assert isinstance(result, Network)
    assert result.s.shape == (3, 2, 2)  # 3 frequencies, 2 x 2 ports


def test_frequency_points_are_preserved():
    result = one_port_2_two_port(make_one_port([0.6, 0.3 + 0.4j, -0.8]))

    np.testing.assert_allclose(result.f, FREQ_HZ)


def test_reflection_at_both_ports_equals_one_port_reflection():
    result = one_port_2_two_port(make_one_port(SAMPLES))

    np.testing.assert_allclose(result.s[:, 0, 0], SAMPLES, atol=1e-12)  # S11 = s
    np.testing.assert_allclose(result.s[:, 1, 1], SAMPLES, atol=1e-12)  # S22 = s


def test_result_is_reciprocal():
    result = one_port_2_two_port(make_one_port(SAMPLES))

    np.testing.assert_allclose(result.s[:, 0, 1], result.s[:, 1, 0], atol=1e-12)


def test_result_is_lossless():
    result = one_port_2_two_port(make_one_port(SAMPLES))

    product = np.conj(np.swapaxes(result.s, 1, 2)) @ result.s
    identity = np.broadcast_to(np.eye(2), (len(SAMPLES), 2, 2))  # S^H S = I

    np.testing.assert_allclose(product, identity, atol=1e-10)


@pytest.mark.parametrize(
    "s11, magnitude, s21_squared",
    [
        # sqrt(1 - 0.36) = 0.8; -(1)^2 * 0.64 = -0.64
        (0.6, 0.8, -0.64),
        # sqrt(1 - 0.64) = 0.6; -(-1)^2 * 0.36 = -0.36
        (-0.8, 0.6, -0.36),
        # sqrt(1 - 0.36) = 0.8; -(j)^2 * 0.64 = 0.64
        (0.6j, 0.8, 0.64),
        # sqrt(1 - 0.36) = 0.8; -(-j)^2 * 0.64 = 0.64
        (-0.6j, 0.8, 0.64),
        # |s| = 0.5; -(0.6+0.8j)^2 * 0.75 = 0.21 - 0.72j
        (0.3 + 0.4j, np.sqrt(0.75), 0.21 - 0.72j),
        # |s| = 0.5; -(0.6-0.8j)^2 * 0.75 = 0.21 + 0.72j
        (0.3 - 0.4j, np.sqrt(0.75), 0.21 + 0.72j),
        # |s| = 0.5; -(-0.6+0.8j)^2 * 0.75 = 0.21 + 0.72j
        (-0.3 + 0.4j, np.sqrt(0.75), 0.21 + 0.72j),
        # |s| = 0.5; -(-0.6-0.8j)^2 * 0.75 = 0.21 - 0.72j
        (-0.3 - 0.4j, np.sqrt(0.75), 0.21 - 0.72j),
    ],
)
def test_transmission_matches_lossless_reciprocal_solution(s11, magnitude, s21_squared):
    result = one_port_2_two_port(make_one_port([s11]))

    for s_transmission in (result.s[0, 1, 0], result.s[0, 0, 1]):
        np.testing.assert_allclose(abs(s_transmission), magnitude, atol=1e-12)
        np.testing.assert_allclose(s_transmission**2, s21_squared, atol=1e-12)


def test_matched_one_port_gives_full_transmission():
    result = one_port_2_two_port(make_one_port([0.0]))

    np.testing.assert_allclose(result.s[0, 0, 0], 0, atol=1e-12)  # S11 = 0
    np.testing.assert_allclose(result.s[0, 1, 1], 0, atol=1e-12)  # S22 = 0
    np.testing.assert_allclose(abs(result.s[0, 1, 0]), 1, atol=1e-12)  # sqrt(1 - 0) = 1
    np.testing.assert_allclose(abs(result.s[0, 0, 1]), 1, atol=1e-12)  # sqrt(1 - 0) = 1


@pytest.mark.parametrize("s11", [1.0, -1.0, 1j, -1j])
def test_totally_reflecting_one_port_gives_no_transmission(s11):
    result = one_port_2_two_port(make_one_port([s11]))

    # |S21| = sqrt(1 - 1) = 0, so S = [[s, 0], [0, s]]
    expected = np.array([[s11, 0], [0, s11]])

    np.testing.assert_allclose(result.s[0], expected, atol=1e-12)


@pytest.mark.parametrize("z0", [50, 75])
def test_both_ports_keep_the_reference_impedance(z0):
    result = one_port_2_two_port(make_one_port([0.6, 0.3 + 0.4j, -0.8], z0=z0))

    # symmetric network: both ports use the one-port's z0 at all 3 frequencies
    np.testing.assert_allclose(result.z0, np.full((3, 2), z0))


# LOOKS WRONG: the input is described as a "lossless one-port", I would expect only the resulting two-port to be lossless, because a lossless one-port has |S11| = 1 and so forces S21 = 0.

# NOT SETTLED: S21 may be +j or -j times (S11/|S11|)*sqrt(1-|S11|^2) and both satisfy every stated property, so which branch should be returned at each frequency (for example, should it keep the phase continuous)?
