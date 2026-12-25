import numpy as np
import pytest

from skrf.mathFunctions import complex_2_db10


@pytest.mark.parametrize(
    "z, expected",
    [
        (1 + 0j, 0.0),                  # |z| = 1, 10*log10(1) = 0
        (10 + 0j, 10.0),                # |z| = 10, 10*log10(10) = 10
        (100j, 20.0),                   # |z| = 100, 10*log10(1e2) = 20
        (-1000 + 0j, 30.0),             # |z| = 1000, 10*log10(1e3) = 30
        (-0.1j, -10.0),                 # |z| = 0.1, 10*log10(1e-1) = -10
        (3 + 4j, 6.989700043360188),    # |z| = 5, 10*log10(5) = 10*0.6989700043360188
        (-3 - 4j, 6.989700043360188),   # |z| = 5, same magnitude in the third quadrant
        (1 + 1j, 1.505149978319906),    # |z| = sqrt(2), 5*log10(2) = 5*0.3010299956639812
        (0.5, -3.010299956639812),      # |z| = 0.5, -10*log10(2) = -10*0.3010299956639812
        (2, 3.010299956639812),         # |z| = 2, 10*log10(2) = 10*0.3010299956639812
    ],
)
def test_scalar_values(z, expected):
    result = complex_2_db10(z)
    assert result == pytest.approx(expected, abs=1e-12)


def test_scalar_input_gives_scalar_real_output():
    result = complex_2_db10(3 + 4j)
    assert np.ndim(result) == 0
    assert not np.iscomplexobj(result)


def test_array_is_evaluated_elementwise():
    z = np.array([1 + 0j, 10j, -100 + 0j, 3 + 4j])
    # 10*log10 of magnitudes 1, 10, 100, 5
    expected = np.array([0.0, 10.0, 20.0, 6.989700043360188])
    result = complex_2_db10(z)
    assert isinstance(result, np.ndarray)
    assert result.shape == z.shape
    assert not np.iscomplexobj(result)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_multidimensional_array_keeps_shape():
    # S-parameter-like shape (frequencies, ports, ports)
    z = np.array([[[1, 10j], [-0.1, 100]], [[1000j, -1], [0.01j, 10]]], dtype=complex)
    # 10*log10 of magnitudes [[1, 10], [0.1, 100]], [[1000, 1], [0.01, 10]]
    expected = np.array(
        [[[0.0, 10.0], [-10.0, 20.0]], [[30.0, 0.0], [-20.0, 10.0]]]
    )
    result = complex_2_db10(z)
    assert result.shape == (2, 2, 2)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_list_input():
    result = complex_2_db10([1j, 10, -100j])
    # 10*log10(1) = 0, 10*log10(10) = 10, 10*log10(100) = 20
    np.testing.assert_allclose(result, [0.0, 10.0, 20.0], rtol=0, atol=1e-12)


def test_phase_does_not_change_result():
    theta = np.linspace(-np.pi, np.pi, 17)
    z = 5 * np.exp(1j * theta)
    # |z| = 5 for every phase, 10*log10(5) = 6.989700043360188
    expected = np.full(theta.shape, 6.989700043360188)
    np.testing.assert_allclose(complex_2_db10(z), expected, rtol=0, atol=1e-12)


def test_very_large_and_very_small_magnitudes():
    z = np.array([1e200 + 0j, 1e-200j])
    # 10*log10(1e200) = 2000, 10*log10(1e-200) = -2000
    np.testing.assert_allclose(complex_2_db10(z), [2000.0, -2000.0], rtol=1e-12)


def test_input_is_not_modified():
    z = np.array([3 + 4j, 10j])
    original = z.copy()
    complex_2_db10(z)
    np.testing.assert_array_equal(z, original)


# LOOKS WRONG: "magnitude in dB" is defined as 10*log10(|z|), whereas for an amplitude such as an S-parameter I would expect 20*log10(|z|); 10*log10 is right only if z is a power-like quantity, which the documentation does not say.
