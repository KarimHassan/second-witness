import numpy as np
import pytest

from gstools import Gaussian
from gstools.field.upscaling import var_coarse_graining


def make_model(dim, var, len_scale):
    # rescale=1 gives cov(r) = var * exp(-(r / len_scale)**2),
    # so the length scale l of the Gaussian covariance is len_scale itself
    return Gaussian(dim=dim, var=var, len_scale=len_scale, rescale=1.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_default_point_volume_returns_model_variance(dim):
    model = make_model(dim, var=2.5, len_scale=3.0)
    # lambda = 0 -> 2.5 * (9 / 9)**(dim / 2) = 2.5
    assert var_coarse_graining(model) == pytest.approx(2.5)


def test_scalar_volume_1d():
    model = make_model(1, var=2.0, len_scale=1.0)
    # lambda = 2**(1/1) = 2; 2 * (1 / (1 + 1))**(1/2) = sqrt(2)
    result = var_coarse_graining(model, 2.0)
    assert result == pytest.approx(1.4142135623730951)


def test_scalar_volume_2d():
    model = make_model(2, var=4.0, len_scale=3.0)
    # lambda = 64**(1/2) = 8; 4 * (9 / (9 + 16))**1 = 1.44
    result = var_coarse_graining(model, 64.0)
    assert result == pytest.approx(1.44)


def test_scalar_volume_3d():
    model = make_model(3, var=5.0, len_scale=3.0)
    # lambda = 512**(1/3) = 8; 5 * (9 / 25)**(3/2) = 5 * 0.216 = 1.08
    result = var_coarse_graining(model, 512.0)
    assert result == pytest.approx(1.08)


def test_array_of_volumes_1d():
    model = make_model(1, var=10.0, len_scale=3.0)
    volumes = np.array([0.0, 8.0])
    # V=0: 10
    # V=8: lambda = 8; 10 * (9 / (9 + 16))**(1/2) = 10 * 0.6 = 6
    result = var_coarse_graining(model, volumes)
    np.testing.assert_allclose(result, [10.0, 6.0])


def test_array_of_volumes_3d():
    model = make_model(3, var=2.0, len_scale=1.0)
    volumes = np.array([0.0, 8.0, 64.0])
    # V=0:  lambda = 0; 2
    # V=8:  lambda = 2; 2 * (1 / 2)**1.5 = 0.7071067811865476
    # V=64: lambda = 4; 2 * (1 / 5)**1.5 = 0.17888543819998318
    expected = [2.0, 0.7071067811865476, 0.17888543819998318]
    result = var_coarse_graining(model, volumes)
    np.testing.assert_allclose(result, expected)


def test_array_shape_is_preserved():
    model = make_model(2, var=4.0, len_scale=3.0)
    volumes = np.array([[0.0, 64.0], [36.0, 576.0]])
    # V=0:   4
    # V=64:  lambda = 8;  4 * 9 / (9 + 16) = 1.44
    # V=36:  lambda = 6;  4 * 9 / (9 + 9) = 2
    # V=576: lambda = 24; 4 * 9 / (9 + 144) = 36 / 153
    expected = np.array([[4.0, 1.44], [2.0, 36.0 / 153.0]])
    result = var_coarse_graining(model, volumes)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_variance_decreases_with_volume(dim):
    model = make_model(dim, var=1.5, len_scale=2.0)
    volumes = np.array([0.0, 0.1, 1.0, 10.0, 100.0])
    result = var_coarse_graining(model, volumes)
    assert np.all(np.diff(result) < 0)
    assert np.all(result > 0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_edge_length_equal_to_twice_length_scale(dim):
    model = make_model(dim, var=8.0, len_scale=2.0)
    # lambda = 4 -> V = 4**dim; 8 * (4 / (4 + 4))**(dim/2) = 8 * 2**(-dim/2)
    result = var_coarse_graining(model, 4.0**dim)
    assert result == pytest.approx(8.0 * 2.0 ** (-dim / 2))


# NOT SETTLED: Is l in the formula `model.len_scale` or the rescaled length (`model.len_scale / model.rescale`), which differ for a Gaussian model with default rescaling?
# NOT SETTLED: For an anisotropic model, should l be the main length scale alone or account for the length scales in the other directions?
