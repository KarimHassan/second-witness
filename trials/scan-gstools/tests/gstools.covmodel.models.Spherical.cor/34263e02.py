import numpy as np
import pytest

from gstools.covmodel.models import Spherical


@pytest.mark.parametrize(
    "h, expected",
    [
        (0.0, 1.0),  # 1 - 0 + 0
        (0.1, 0.8505),  # 1 - 0.15 + 0.5 * 0.001
        (0.25, 0.6328125),  # 1 - 0.375 + 0.5 * 0.015625
        (0.5, 0.3125),  # 1 - 0.75 + 0.5 * 0.125
        (0.75, 0.0859375),  # 1 - 1.125 + 0.5 * 0.421875
        (0.9, 0.0145),  # 1 - 1.35 + 0.5 * 0.729
    ],
)
def test_cor_inside_range(h, expected):
    assert Spherical().cor(h) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("h", [1.0, 1.0001, 1.5, 2.0, 10.0, 1e6])
def test_cor_is_zero_at_and_beyond_range(h):
    # rho = 0 for h >= 1
    assert Spherical().cor(h) == pytest.approx(0.0, abs=1e-12)


def test_cor_is_continuous_at_range():
    # for h = 1 - d: rho = 1.5 * d**2 - 0.5 * d**3
    d = 1e-4
    expected = 1.5 * d**2 - 0.5 * d**3
    assert Spherical().cor(1.0 - d) == pytest.approx(expected, rel=1e-6)


def test_cor_array_mixed_inside_and_outside():
    h = np.array([0.0, 0.5, 1.0, 2.0])
    # [1, 1 - 0.75 + 0.0625, 0, 0]
    expected = np.array([1.0, 0.3125, 0.0, 0.0])
    np.testing.assert_allclose(Spherical().cor(h), expected, atol=1e-12)


def test_cor_preserves_2d_shape():
    h = np.array([[0.25, 0.5], [0.75, 3.0]])
    # [[1 - 0.375 + 0.0078125, 0.3125], [0.0859375, 0]]
    expected = np.array([[0.6328125, 0.3125], [0.0859375, 0.0]])
    result = Spherical().cor(h)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_cor_integer_input():
    h = np.array([0, 1, 2])
    # [1 - 0 + 0, 0, 0]
    np.testing.assert_allclose(
        Spherical().cor(h), [1.0, 0.0, 0.0], atol=1e-12
    )


def test_cor_does_not_modify_input():
    h = np.array([0.0, 0.5, 2.0])
    original = h.copy()
    Spherical().cor(h)
    np.testing.assert_array_equal(h, original)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cor_same_in_all_valid_dimensions(dim):
    # 1 - 0.75 + 0.0625 = 0.3125
    assert Spherical(dim=dim).cor(0.5) == pytest.approx(0.3125)


def test_cor_uses_normalized_distance_only():
    model = Spherical(var=4.0, len_scale=10.0, nugget=2.0)
    # h is already normalized: 1 - 0.75 + 0.0625 = 0.3125
    assert model.cor(0.5) == pytest.approx(0.3125)


def test_cor_is_non_increasing_and_bounded():
    result = np.asarray(Spherical().cor(np.linspace(0.0, 2.0, 401)))
    assert np.all(np.diff(result) <= 1e-12)
    assert np.all(result >= -1e-12)
    assert np.all(result <= 1.0 + 1e-12)


# LOOKS WRONG: the model is derived from the "relative intersection area of two spheres in 3D", I would expect "relative intersection volume", because two spheres in 3D overlap in a volume and the cubic polynomial given is the normalized overlap volume.
