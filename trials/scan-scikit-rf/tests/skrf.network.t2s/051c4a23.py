import numpy as np
import pytest

from skrf.network import t2s

# Convention from the cited Wikipedia article: [b1, a1]^T = T [a2, b2]^T
# and [b1, b2]^T = S [a1, a2]^T. Solving these for a 2-port gives
#   S11 = T12/T22    S12 = det(T)/T22
#   S21 = 1/T22      S22 = -T21/T22


def _s_to_t_2port(s):
    """Wikipedia S -> T formulas, used only to build test inputs."""
    s11, s12 = s[..., 0, 0], s[..., 0, 1]
    s21, s22 = s[..., 1, 0], s[..., 1, 1]
    t = np.empty(s.shape, dtype=complex)
    t[..., 0, 0] = -(s11 * s22 - s12 * s21) / s21
    t[..., 0, 1] = s11 / s21
    t[..., 1, 0] = -s22 / s21
    t[..., 1, 1] = 1 / s21
    return t


def _random_complex(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_identity_t_is_ideal_thru():
    t = np.array([[[1, 0], [0, 1]]], dtype=complex)
    # S11 = 0/1 = 0, S12 = 1/1 = 1, S21 = 1/1 = 1, S22 = -0/1 = 0
    expected = np.array([[[0, 1], [1, 0]]], dtype=complex)
    np.testing.assert_allclose(t2s(t), expected, atol=1e-12)


def test_real_valued_entries_in_complex_array():
    t = np.array([[[0.5, 0.2], [0.3, 2.0]]], dtype=complex)
    # det(T) = 0.5*2.0 - 0.2*0.3 = 0.94
    # S11 = 0.2/2 = 0.1,  S12 = 0.94/2 = 0.47
    # S21 = 1/2 = 0.5,    S22 = -0.3/2 = -0.15
    expected = np.array([[[0.1, 0.47], [0.5, -0.15]]], dtype=complex)
    np.testing.assert_allclose(t2s(t), expected, atol=1e-12)


def test_complex_nonreciprocal_network():
    t = np.array([[[1 + 1j, 2j], [1, 2]]], dtype=complex)
    # det(T) = (1+1j)*2 - 2j*1 = 2
    # S11 = 2j/2 = 1j,    S12 = 2/2 = 1
    # S21 = 1/2 = 0.5,    S22 = -1/2 = -0.5
    expected = np.array([[[1j, 1], [0.5, -0.5]]], dtype=complex)
    np.testing.assert_allclose(t2s(t), expected, atol=1e-12)


@pytest.mark.parametrize("theta", [0.3, np.pi / 2, 2.5])
def test_matched_lossless_line(theta):
    t = np.array([[[np.exp(-1j * theta), 0], [0, np.exp(1j * theta)]]])
    # det(T) = 1, so S12 = 1/exp(j theta) = exp(-j theta)
    # S21 = 1/T22 = exp(-j theta), S11 = S22 = 0
    d = np.exp(-1j * theta)
    expected = np.array([[[0, d], [d, 0]]])
    np.testing.assert_allclose(t2s(t), expected, atol=1e-12)


def test_frequency_points_are_converted_independently():
    t = np.array(
        [
            [[1, 0], [0, 1]],
            [[0.5, 0], [0, 2]],
            [[1 + 1j, 2j], [1, 2]],
        ],
        dtype=complex,
    )
    # f0: thru
    # f1: det = 1, S12 = 1/2, S21 = 1/2, S11 = S22 = 0
    # f2: det = 2, S = [[2j/2, 2/2], [1/2, -1/2]]
    expected = np.array(
        [
            [[0, 1], [1, 0]],
            [[0, 0.5], [0.5, 0]],
            [[1j, 1], [0.5, -0.5]],
        ],
        dtype=complex,
    )
    result = t2s(t)
    assert result.shape == (3, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_result_satisfies_defining_wave_relations():
    rng = np.random.default_rng(1)
    t = _random_complex(rng, (6, 2, 2))
    right = _random_complex(rng, (6, 2, 1))  # [a2, b2]
    left = t @ right                         # [b1, a1]
    a2, b2 = right[:, 0], right[:, 1]
    b1, a1 = left[:, 0], left[:, 1]
    incident = np.stack([a1, a2], axis=1)
    reflected = np.stack([b1, b2], axis=1)
    # by definition: [b1, b2] = S [a1, a2]
    np.testing.assert_allclose(t2s(t) @ incident, reflected, atol=1e-9)


def test_recovers_s_used_to_build_t():
    rng = np.random.default_rng(2)
    s = _random_complex(rng, (5, 2, 2))
    # T is built from S with the Wikipedia formulas, so t2s must return S
    np.testing.assert_allclose(t2s(_s_to_t_2port(s)), s, atol=1e-9)


def test_product_of_t_matrices_is_cascade():
    sa = np.array([[[0.1, 0.7j], [0.8, 0.2]]], dtype=complex)
    sb = np.array([[[0.3j, 0.6], [0.5, -0.4]]], dtype=complex)
    t = _s_to_t_2port(sa) @ _s_to_t_2port(sb)

    # signal-flow cascade: loop denominator D = 1 - Sa22*Sb11
    d = 1 - 0.2 * 0.3j
    expected = np.array(
        [[
            [
                0.1 + 0.7j * 0.8 * 0.3j / d,  # Sa11 + Sa12*Sa21*Sb11/D
                0.7j * 0.6 / d,               # Sa12*Sb12/D
            ],
            [
                0.8 * 0.5 / d,                # Sa21*Sb21/D
                -0.4 + 0.6 * 0.5 * 0.2 / d,   # Sb22 + Sb12*Sb21*Sa22/D
            ],
        ]]
    )
    np.testing.assert_allclose(t2s(t), expected, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3])
def test_multiport_identity_t_is_matched_lossless_reciprocal(n):
    t = np.tile(np.eye(2 * n, dtype=complex), (4, 1, 1))
    s = t2s(t)
    assert s.shape == (4, 2 * n, 2 * n)
    # Identity T passes each wave straight through, for any port numbering:
    # no reflection (diag = 0), S = S^T, and S^H S = I
    np.testing.assert_allclose(
        np.diagonal(s, axis1=1, axis2=2), 0, atol=1e-12
    )
    np.testing.assert_allclose(s, s.transpose(0, 2, 1), atol=1e-12)
    np.testing.assert_allclose(s.conj().transpose(0, 2, 1) @ s, t, atol=1e-12)


# LOOKS WRONG: "See Also" under t2s lists t2s itself, I would expect only other functions there, since a self-reference points the reader nowhere.

# NOT SETTLED: port numbering for 2N-ports with N > 1 is not stated; are ports 1..N the inputs and N+1..2N the outputs, or some other arrangement such as interleaved pairs?
# NOT SETTLED: the wave ordering of T is not written out and other conventions exist; is it Wikipedia's [b1, a1] = T [a2, b2], as these tests assume, or for example [a1, b1] = T [b2, a2]?
