import numpy as np
import pytest

from skrf.network import cascade_2port_s


THRU = np.array([[0, 1], [1, 0]], dtype=complex)


def _random_s(shape, seed):
    rng = np.random.default_rng(seed)
    size = shape + (2, 2)
    # Each entry has magnitude below 0.6*sqrt(2) < 1, so 1 - A22*B11 != 0
    return 0.6 * (rng.uniform(-1, 1, size) + 1j * rng.uniform(-1, 1, size))


def test_hand_computed_real_asymmetric():
    A = np.array([[0.1, 0.8], [0.7, 0.2]], dtype=complex)
    B = np.array([[0.3, 0.6], [0.5, 0.4]], dtype=complex)
    # D = 1 - A22*B11 = 1 - 0.2*0.3 = 0.94
    expected = np.array(
        [
            [
                0.1 + 0.168 / 0.94,  # A11 + A12*B11*A21/D = 0.1 + 0.8*0.3*0.7/0.94
                0.48 / 0.94,  # A12*B12/D = 0.8*0.6/0.94
            ],
            [
                0.35 / 0.94,  # B21*A21/D = 0.5*0.7/0.94
                0.4 + 0.06 / 0.94,  # B22 + B21*A22*B12/D = 0.4 + 0.5*0.2*0.6/0.94
            ],
        ]
    )
    np.testing.assert_allclose(cascade_2port_s(A, B), expected, rtol=1e-12)


def test_hand_computed_complex():
    A = np.array([[0.5j, 0.5], [0.5, 0.5j]])
    B = A.copy()
    # D = 1 - (0.5j)(0.5j) = 1.25
    # C11 = C22 = 0.5j + 0.5*0.5j*0.5/1.25 = 0.5j + 0.1j = 0.6j
    # C12 = C21 = 0.5*0.5/1.25 = 0.2
    expected = np.array([[0.6j, 0.2], [0.2, 0.6j]])
    np.testing.assert_allclose(cascade_2port_s(A, B), expected, rtol=1e-12)


@pytest.mark.parametrize("thru_first", [True, False])
def test_thru_is_identity(thru_first):
    A = np.array([[0.1 + 0.2j, 0.3 - 0.4j], [0.5 + 0.1j, -0.2 + 0.3j]])
    result = cascade_2port_s(THRU, A) if thru_first else cascade_2port_s(A, THRU)
    # A thru adds no reflection, phase or loss, so the result equals A
    np.testing.assert_allclose(result, A, rtol=1e-12)


def test_matched_networks_multiply_transmissions():
    A = np.array([[0, 0.2], [0.5j, 0]], dtype=complex)
    B = np.array([[0, 0.3j], [0.4, 0]], dtype=complex)
    # D = 1, C12 = 0.2*0.3j = 0.06j, C21 = 0.4*0.5j = 0.2j
    expected = np.array([[0, 0.06j], [0.2j, 0]])
    np.testing.assert_allclose(cascade_2port_s(A, B), expected, atol=1e-15)


def test_blocking_first_network_isolates_ports():
    A = np.array([[0.3, 0], [0, 0.5]], dtype=complex)
    B = np.array([[0.4, 0.9], [0.8, 0.2]], dtype=complex)
    # D = 1 - 0.5*0.4 = 0.8
    # C11 = A11 = 0.3, C12 = C21 = 0
    # C22 = 0.2 + 0.8*0.5*0.9/0.8 = 0.2 + 0.45 = 0.65
    expected = np.array([[0.3, 0], [0, 0.65]])
    np.testing.assert_allclose(cascade_2port_s(A, B), expected, atol=1e-15)


def test_satisfies_wave_equations_of_connection():
    A = _random_s((), 1)
    B = _random_s((), 2)
    C = cascade_2port_s(A, B)
    for a0, b1 in [(1, 0), (0, 1)]:
        # Unknowns x, y: x leaves A port 1 into B, y leaves B port 0 into A
        # x = A21*a0 + A22*y ; y = B11*x + B12*b1
        x, y = np.linalg.solve(
            np.array([[1, -A[1, 1]], [-B[0, 0], 1]]),
            np.array([A[1, 0] * a0, B[0, 1] * b1]),
        )
        out0 = A[0, 0] * a0 + A[0, 1] * y
        out1 = B[1, 0] * x + B[1, 1] * b1
        np.testing.assert_allclose(C @ np.array([a0, b1]), [out0, out1], rtol=1e-12)


@pytest.mark.parametrize("shape", [(1,), (5,), (2, 3)])
def test_batched_inputs_match_per_matrix_formula(shape):
    A = _random_s(shape, 3)
    B = _random_s(shape, 4)
    C = cascade_2port_s(A, B)
    assert C.shape == shape + (2, 2)
    for i in np.ndindex(shape):
        a, b = A[i], B[i]
        d = 1 - a[1, 1] * b[0, 0]
        expected = np.array(
            [
                # [A11 + A12*B11*A21/D, A12*B12/D]
                [a[0, 0] + a[0, 1] * b[0, 0] * a[1, 0] / d, a[0, 1] * b[0, 1] / d],
                # [B21*A21/D, B22 + B21*A22*B12/D]
                [b[1, 0] * a[1, 0] / d, b[1, 1] + b[1, 0] * a[1, 1] * b[0, 1] / d],
            ]
        )
        np.testing.assert_allclose(C[i], expected, rtol=1e-12)


def test_associative():
    A, B, C = (_random_s((4,), seed) * 0.5 for seed in (5, 6, 7))
    left = cascade_2port_s(cascade_2port_s(A, B), C)
    right = cascade_2port_s(A, cascade_2port_s(B, C))
    np.testing.assert_allclose(left, right, rtol=1e-10)


def test_lossless_networks_stay_lossless():
    def lossless(r, phase):
        t = np.sqrt(1 - r**2)
        return np.exp(1j * phase) * np.array([[r, 1j * t], [1j * t, r]])

    C = cascade_2port_s(lossless(0.6, 0.3), lossless(0.8, -1.1))
    # A cascade of lossless networks is lossless: C^H C = I
    np.testing.assert_allclose(C.conj().T @ C, np.eye(2), atol=1e-12)


# NOT SETTLED: both inputs are documented as (..., 2, 2) but their leading dimensions are not related, so should a single (2, 2) matrix broadcast against a stack of shape (N, 2, 2), or must the shapes match?
