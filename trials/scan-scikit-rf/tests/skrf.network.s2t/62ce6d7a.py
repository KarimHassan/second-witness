import numpy as np
import pytest

from skrf.network import s2t


# The cited sources use two orderings of the wave vectors:
#   A: [b1, a1] = T [a2, b2]
#   B: [a1, b1] = T [b2, a2]
# They are related by T_B = P T_A P, where P swaps the two entries.
# The value tests below hold under either ordering.

GENERAL_S = np.array(
    [[[0.1 + 0.2j, 0.3 - 0.1j],
      [0.5 + 0.5j, -0.2 + 0.1j]]]
)


def _cascade_2port(a, b):
    """Connect port 2 of a to port 1 of b using signal-flow results."""
    d = 1 - a[:, 1, 1] * b[:, 0, 0]
    out = np.empty_like(a)
    out[:, 0, 0] = a[:, 0, 0] + a[:, 0, 1] * b[:, 0, 0] * a[:, 1, 0] / d
    out[:, 0, 1] = a[:, 0, 1] * b[:, 0, 1] / d
    out[:, 1, 0] = b[:, 1, 0] * a[:, 1, 0] / d
    out[:, 1, 1] = b[:, 1, 1] + b[:, 1, 0] * a[:, 1, 1] * b[:, 0, 1] / d
    return out


def _random_s(nfreq, nports, seed):
    rng = np.random.default_rng(seed)
    shape = (nfreq, nports, nports)
    return 0.3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def test_ideal_thru_gives_identity():
    s = np.array([[[0, 1], [1, 0]]], dtype=complex)
    # S21 = 1, det(S) = -1
    # diagonal: -det(S)/S21 = 1 and 1/S21 = 1
    # off-diagonal: S11/S21 = 0 and -S22/S21 = 0
    expected = np.array([[[1, 0], [0, 1]]], dtype=complex)
    np.testing.assert_allclose(s2t(s), expected, atol=1e-12)


def test_matched_attenuator_is_diagonal():
    s = np.array([[[0, 0.5], [0.5, 0]]], dtype=complex)
    t = s2t(s)
    np.testing.assert_allclose([t[0, 0, 1], t[0, 1, 0]], [0, 0], atol=1e-12)
    # diagonal is {S12 = 0.5, 1/S21 = 2}; the order depends on the convention
    np.testing.assert_allclose(np.sort_complex(np.diag(t[0])), [0.5, 2], atol=1e-12)


def test_nonreciprocal_matched_network():
    s = np.array([[[0, 0.25], [2, 0]]], dtype=complex)
    t = s2t(s)
    np.testing.assert_allclose([t[0, 0, 1], t[0, 1, 0]], [0, 0], atol=1e-12)
    # diagonal is {S12 = 0.25, 1/S21 = 1/2 = 0.5}
    np.testing.assert_allclose(np.sort_complex(np.diag(t[0])), [0.25, 0.5], atol=1e-12)


def test_general_2port_matches_a_documented_convention():
    # S11*S22 = -0.04-0.03j, S12*S21 = 0.2+0.1j, det(S) = -0.24-0.13j
    # 1/S21 = 1/(0.5+0.5j) = 1-1j
    # -det(S)/S21 = (0.24+0.13j)(1-1j) = 0.37-0.11j
    # S11/S21 = (0.1+0.2j)(1-1j) = 0.3+0.1j
    # -S22/S21 = (0.2-0.1j)(1-1j) = 0.1-0.3j
    convention_a = np.array([[0.37 - 0.11j, 0.3 + 0.1j],
                             [0.1 - 0.3j, 1 - 1j]])
    convention_b = np.array([[1 - 1j, 0.1 - 0.3j],
                             [0.3 + 0.1j, 0.37 - 0.11j]])
    t = s2t(GENERAL_S)[0]
    assert (np.allclose(t, convention_a, atol=1e-12)
            or np.allclose(t, convention_b, atol=1e-12))


def test_general_2port_trace():
    t = s2t(GENERAL_S)[0]
    # trace = -det(S)/S21 + 1/S21 = (0.37-0.11j) + (1-1j) = 1.37-1.11j
    np.testing.assert_allclose(np.trace(t), 1.37 - 1.11j, atol=1e-12)


def test_general_2port_determinant():
    t = s2t(GENERAL_S)[0]
    # det(T) = S12/S21 = (0.3-0.1j)(1-1j) = 0.2-0.4j
    np.testing.assert_allclose(np.linalg.det(t), 0.2 - 0.4j, atol=1e-12)


def test_cascade_is_matrix_product():
    a = _random_s(5, 2, seed=1)
    b = _random_s(5, 2, seed=2)
    # wave cascading matrices multiply: T(a cascaded with b) = T(a) @ T(b)
    np.testing.assert_allclose(
        s2t(_cascade_2port(a, b)), s2t(a) @ s2t(b), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("nports", [2, 4, 6])
def test_output_shape_matches_input(nports):
    s = _random_s(3, nports, seed=3)
    assert s2t(s).shape == (3, nports, nports)


@pytest.mark.parametrize("nports", [2, 4, 6])
def test_frequencies_are_converted_independently(nports):
    s = _random_s(4, nports, seed=4)
    t = s2t(s)
    for f in range(s.shape[0]):
        np.testing.assert_allclose(t[f], s2t(s[f:f + 1])[0], rtol=1e-10, atol=1e-10)


# NOT SETTLED: The cited sources allow [b1,a1]=T[a2,b2] or [a1,b1]=T[b2,a2], which swaps the T entries; which ordering of the wave vectors does s2t return?
# NOT SETTLED: For 2N-ports with N>1, the input and output ports are not identified; are inputs ports 1..N and outputs N+1..2N (with port i paired to N+i), or is another numbering meant?
