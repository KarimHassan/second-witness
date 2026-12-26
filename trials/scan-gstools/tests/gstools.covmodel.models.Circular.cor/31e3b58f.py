import numpy as np
import pytest

from gstools.covmodel.models import Circular


@pytest.fixture
def model():
    return Circular(dim=2)


def test_cor_at_origin_is_one(model):
    # 2/pi * (arccos(0) - 0) = 2/pi * pi/2 = 1
    assert model.cor(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "h, expected",
    [
        # 2/pi * (pi/3 - 1/2 * sqrt(3)/2) = 2/3 - sqrt(3)/(2 pi)
        (0.5, 2.0 / 3.0 - np.sqrt(3.0) / (2.0 * np.pi)),
        # 2/pi * (pi/4 - sqrt(2)/2 * sqrt(2)/2) = 1/2 - 1/pi
        (np.sqrt(2.0) / 2.0, 0.5 - 1.0 / np.pi),
        # 2/pi * (pi/6 - sqrt(3)/2 * 1/2) = 1/3 - sqrt(3)/(2 pi)
        (np.sqrt(3.0) / 2.0, 1.0 / 3.0 - np.sqrt(3.0) / (2.0 * np.pi)),
        # 2/pi * (arccos(0.6) - 0.6 * 0.8) = 2/pi * (arccos(0.6) - 0.48)
        (0.6, 2.0 / np.pi * (np.arccos(0.6) - 0.48)),
        # 2/pi * (arccos(0.8) - 0.8 * 0.6) = 2/pi * (arccos(0.8) - 0.48)
        (0.8, 2.0 / np.pi * (np.arccos(0.8) - 0.48)),
    ],
)
def test_cor_inside_support(model, h, expected):
    assert model.cor(h) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("h", [1.0, 1.0001, 1.5, 2.0, 100.0])
def test_cor_is_zero_at_and_beyond_range(model, h):
    # rho = 0 for h >= 1; at h = 1 both branches give arccos(1) - 0 = 0
    assert model.cor(h) == pytest.approx(0.0, abs=1e-12)


def test_cor_array_input_mixed_ranges(model):
    h = np.array([0.0, 0.5, 1.0, 3.0])
    # [1, 2/3 - sqrt(3)/(2 pi), 0, 0]
    expected = np.array(
        [1.0, 2.0 / 3.0 - np.sqrt(3.0) / (2.0 * np.pi), 0.0, 0.0]
    )
    result = model.cor(h)
    assert np.shape(result) == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_cor_preserves_2d_shape(model):
    h = np.array([[0.0, np.sqrt(2.0) / 2.0], [2.0, 0.0]])
    # [[1, 1/2 - 1/pi], [0, 1]]
    expected = np.array([[1.0, 0.5 - 1.0 / np.pi], [0.0, 1.0]])
    result = model.cor(h)
    assert np.shape(result) == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_cor_matches_formula_on_grid(model):
    h = np.linspace(0.0, 0.999, 200)
    # 2/pi * (arccos(h) - h * sqrt(1 - h^2))
    expected = 2.0 / np.pi * (np.arccos(h) - h * np.sqrt(1.0 - h**2))
    np.testing.assert_allclose(model.cor(h), expected, rtol=1e-10, atol=1e-12)


def test_cor_is_monotonically_decreasing_and_bounded(model):
    h = np.linspace(0.0, 2.0, 401)
    result = model.cor(h)
    assert np.all(np.isfinite(result))
    assert np.all(np.diff(result) <= 1e-12)
    assert np.all(result >= -1e-12)
    assert np.all(result <= 1.0 + 1e-12)


def test_cor_takes_normalized_distance():
    model = Circular(dim=2, var=3.0, len_scale=7.0, nugget=0.5)
    # h is already normalized, so var, len_scale and nugget do not enter:
    # cor(0.5) = 2/3 - sqrt(3)/(2 pi)
    expected = 2.0 / 3.0 - np.sqrt(3.0) / (2.0 * np.pi)
    assert model.cor(0.5) == pytest.approx(expected, rel=1e-12)
