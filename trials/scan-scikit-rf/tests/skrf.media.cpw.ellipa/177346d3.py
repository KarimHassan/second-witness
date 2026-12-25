import numpy as np
import pytest

from skrf.media.cpw import ellipa

# Definitions used (k is the elliptic modulus, as in the K(k)/K'(k) notation):
#   K(k)  = pi / (2 * AGM(1, k'))     with k' = sqrt(1 - k**2)
#   K'(k) = K(k') = pi / (2 * AGM(1, k))
#   K(k) / K'(k) = AGM(1, k) / AGM(1, k')

# The documented maximum relative error is "about 2 ppm"; 3 ppm allows for "about".
RTOL = 3e-6


def _agm(a, b):
    for _ in range(40):
        a, b = 0.5 * (a + b), np.sqrt(a * b)
    return a


def _exact_ratio(k):
    # (1 - k) * (1 + k) avoids cancellation in 1 - k**2 near k = 1
    kp = np.sqrt((1.0 - k) * (1.0 + k))
    return _agm(1.0, k) / _agm(1.0, kp)


@pytest.mark.parametrize(
    "k, expected",
    [
        # k = k' = 1/sqrt(2), so K = K' and the ratio is 1
        (1 / np.sqrt(2), 1.0),
        # elliptic singular value k = sqrt(2) - 1: K'/K = sqrt(2), K/K' = 1/sqrt(2)
        (np.sqrt(2) - 1, 1 / np.sqrt(2)),
        # complement of the above: K/K' = sqrt(2)
        (np.sqrt(1 - (np.sqrt(2) - 1) ** 2), np.sqrt(2)),
        # singular value k = sin(15 deg): K'/K = sqrt(3), K/K' = 1/sqrt(3)
        ((np.sqrt(6) - np.sqrt(2)) / 4, 1 / np.sqrt(3)),
        # complement k = cos(15 deg): K/K' = sqrt(3)
        ((np.sqrt(6) + np.sqrt(2)) / 4, np.sqrt(3)),
        # singular value k = 3 - 2*sqrt(2): K'/K = 2, K/K' = 1/2
        (3 - 2 * np.sqrt(2), 0.5),
        # complement of the above: K/K' = 2
        (np.sqrt(1 - (3 - 2 * np.sqrt(2)) ** 2), 2.0),
    ],
)
def test_exact_singular_values(k, expected):
    assert ellipa(k) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize(
    "k",
    [1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.707, 0.708, 0.72, 0.8, 0.9, 0.99, 0.999, 0.999999],
)
def test_matches_elliptic_integral_ratio(k):
    # expected = AGM(1, k) / AGM(1, sqrt((1 - k) * (1 + k)))
    expected = _exact_ratio(k)
    assert ellipa(k) == pytest.approx(expected, rel=RTOL)


def test_dense_sweep_within_documented_error():
    k = np.linspace(0.001, 0.999, 1999)
    # expected = AGM(1, k) / AGM(1, k'), evaluated elementwise
    expected = _exact_ratio(k)
    np.testing.assert_allclose(ellipa(k), expected, rtol=RTOL)


def test_array_input_preserves_shape_and_values():
    k = np.array([[0.1, 0.5], [0.8, 0.95]])
    result = ellipa(k)
    assert np.shape(result) == (2, 2)
    # expected = AGM(1, k) / AGM(1, k'), evaluated elementwise
    np.testing.assert_allclose(result, _exact_ratio(k), rtol=RTOL)


@pytest.mark.parametrize("k", [0.05, 0.25, 0.6, 0.75, 0.97])
def test_complementary_modulus_gives_reciprocal(k):
    kp = np.sqrt(1 - k**2)
    # [K(k)/K'(k)] * [K(k')/K'(k')] = [K(k)/K(k')] * [K(k')/K(k)] = 1
    # two approximations, each about 2 ppm, so allow twice the tolerance
    assert ellipa(k) * ellipa(kp) == pytest.approx(1.0, rel=2 * RTOL)


def test_strictly_increasing_in_k():
    # K(k) increases and K'(k) decreases with k, so the ratio increases
    k = np.linspace(0.01, 0.99, 99)
    assert np.all(np.diff(ellipa(k)) > 0)
