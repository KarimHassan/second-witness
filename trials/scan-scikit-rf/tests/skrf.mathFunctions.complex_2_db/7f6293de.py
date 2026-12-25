import numpy as np
import pytest

from skrf.mathFunctions import complex_2_db


@pytest.mark.parametrize(
    "z, expected",
    [
        (1 + 0j, 0.0),  # |z| = 1, 20*log10(1) = 0
        (10 + 0j, 20.0),  # |z| = 10, 20*log10(10) = 20
        (0.1 + 0j, -20.0),  # |z| = 0.1, 20*log10(0.1) = -20
        (100j, 40.0),  # |z| = 100, 20*log10(100) = 40
        (-10 + 0j, 20.0),  # |z| = 10, 20*log10(10) = 20
        (-1j, 0.0),  # |z| = 1, 20*log10(1) = 0
        (3 + 4j, 13.979400086720377),  # |z| = sqrt(9+16) = 5, 20*log10(5)
        (1 + 1j, 3.010299956639812),  # |z| = sqrt(2), 20*log10(sqrt(2)) = 10*log10(2)
        (-6 - 8j, 20.0),  # |z| = sqrt(36+64) = 10, 20*log10(10) = 20
    ],
)
def test_complex_scalar(z, expected):
    assert complex_2_db(z) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "z, expected",
    [
        (10, 20.0),  # 20*log10(10) = 20
        (-100.0, 40.0),  # 20*log10(|-100|) = 40
        (2.0, 6.020599913279624),  # 20*log10(2)
        (0.5, -6.020599913279624),  # 20*log10(0.5) = -20*log10(2)
    ],
)
def test_real_scalar(z, expected):
    assert complex_2_db(z) == pytest.approx(expected, abs=1e-12)


def test_array_is_elementwise():
    z = np.array([1 + 0j, 10j, -100 + 0j, 3 + 4j])
    # 20*log10 of |z| = [1, 10, 100, 5]
    expected = np.array([0.0, 20.0, 40.0, 13.979400086720377])
    result = complex_2_db(z)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_multidimensional_array_keeps_shape():
    z = np.array([[1j, -10], [0.1j, 1000]])
    # |z| = [[1, 10], [0.1, 1000]], 20*log10 gives [[0, 20], [-20, 60]]
    expected = np.array([[0.0, 20.0], [-20.0, 60.0]])
    result = complex_2_db(z)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_list_input():
    result = complex_2_db([1 + 0j, 10 + 0j, 6 + 8j])
    # |z| = [1, 10, 10], 20*log10 gives [0, 20, 20]
    np.testing.assert_allclose(result, [0.0, 20.0, 20.0], rtol=0, atol=1e-12)


def test_result_is_real():
    result = complex_2_db(np.array([1 + 2j, -3 - 4j]))
    # a magnitude in dB is a real quantity
    assert np.isrealobj(result)


def test_phase_does_not_affect_result():
    phases = np.linspace(-np.pi, np.pi, 17)
    z = 10 * np.exp(1j * phases)
    # |z| = 10 for every phase, 20*log10(10) = 20
    np.testing.assert_allclose(complex_2_db(z), np.full(17, 20.0), rtol=0, atol=1e-12)


def test_input_is_not_modified():
    z = np.array([3 + 4j, 1j])
    original = z.copy()
    complex_2_db(z)
    np.testing.assert_array_equal(z, original)
