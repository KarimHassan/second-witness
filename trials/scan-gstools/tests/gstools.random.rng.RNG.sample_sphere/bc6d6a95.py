import numpy as np
import pytest

from gstools.random.rng import RNG

# number of samples for the statistical tests
N = 100_000
DIMS = [1, 2, 3]


def draw(dim, size=N, seed=20240101):
    return np.asarray(RNG(seed=seed).sample_sphere(dim, size=size))


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("size", [1, 2, 3, 17, 1000])
def test_shape_is_dim_by_size(dim, size):
    coord = RNG(seed=1).sample_sphere(dim, size=size)
    assert isinstance(coord, np.ndarray)
    assert coord.shape == (dim, size)


@pytest.mark.parametrize("dim", DIMS)
def test_default_size_gives_one_point_on_sphere(dim):
    coord = np.asarray(RNG(seed=2).sample_sphere(dim))
    # one point has dim coordinates
    assert coord.size == dim
    # unit sphere: x^2 + ... = 1
    assert np.sum(coord**2) == pytest.approx(1.0)


@pytest.mark.parametrize("dim", DIMS)
def test_all_points_lie_on_unit_sphere(dim):
    coord = draw(dim)
    # each column is a point with Euclidean norm 1
    np.testing.assert_allclose(np.linalg.norm(coord, axis=0), 1.0, atol=1e-10)


def test_dim1_values_are_plus_or_minus_one():
    coord = draw(1)
    # the sphere in one dimension is {x : |x| = 1} = {-1, +1}
    np.testing.assert_allclose(np.abs(coord), 1.0, atol=1e-12)


def test_dim1_both_points_equally_likely():
    coord = draw(1)
    # uniform on two points: P(+1) = 1/2
    # std error = sqrt(0.25 / 1e5) = 0.0016, tolerance is about 6 of these
    assert np.mean(coord > 0) == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("dim", DIMS)
def test_mean_is_zero(dim):
    coord = draw(dim)
    # by symmetry E[x_i] = 0; std error <= 1 / sqrt(1e5) = 0.0032
    np.testing.assert_allclose(coord.mean(axis=1), np.zeros(dim), atol=0.02)


@pytest.mark.parametrize("dim", DIMS)
def test_second_moments_are_isotropic(dim):
    coord = draw(dim)
    second = coord @ coord.T / N
    # sum_i E[x_i^2] = 1 and symmetry give E[x_i^2] = 1/dim, E[x_i x_j] = 0
    np.testing.assert_allclose(second, np.eye(dim) / dim, atol=0.01)


def test_dim2_angle_is_uniform():
    x, y = draw(2)
    angle = np.arctan2(y, x)
    hist, _ = np.histogram(angle, bins=16, range=(-np.pi, np.pi))
    # uniform angle: each of 16 bins holds 1/16 = 0.0625
    # std error = sqrt(0.0625 * 0.9375 / 1e5) = 0.00077
    np.testing.assert_allclose(hist / N, 0.0625, atol=0.005)


def test_dim2_moments_of_uniform_circle():
    coord = draw(2)
    # E|cos t| = 2/pi = 0.6366
    np.testing.assert_allclose(np.abs(coord).mean(axis=1), 2 / np.pi, atol=0.007)
    # E[cos^4 t] = 3/8 = 0.375
    np.testing.assert_allclose((coord**4).mean(axis=1), 3 / 8, atol=0.008)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_dim3_each_coordinate_is_uniform(axis):
    coord = draw(3)
    hist, _ = np.histogram(coord[axis], bins=10, range=(-1.0, 1.0))
    # Archimedes: on the 2-sphere each coordinate is uniform on [-1, 1]
    # so each of 10 bins holds 1/10 = 0.1; std error = 0.00095
    np.testing.assert_allclose(hist / N, 0.1, atol=0.006)


def test_dim3_azimuth_is_uniform():
    x, y, _ = draw(3)
    hist, _ = np.histogram(np.arctan2(y, x), bins=8, range=(-np.pi, np.pi))
    # 1/8 = 0.125 per bin; std error = 0.00105
    np.testing.assert_allclose(hist / N, 0.125, atol=0.007)


@pytest.mark.parametrize("dim", [2, 3])
def test_orthants_equally_populated(dim):
    coord = draw(dim)
    index = sum((coord[i] > 0).astype(int) << i for i in range(dim))
    frac = np.bincount(index, minlength=2**dim) / N
    # 2^dim orthants of equal area: 1/4 for dim=2, 1/8 for dim=3
    np.testing.assert_allclose(frac, 1 / 2**dim, atol=0.008)


@pytest.mark.parametrize("dim", DIMS)
def test_same_seed_reproduces_samples(dim):
    first = draw(dim, size=100, seed=1234)
    second = draw(dim, size=100, seed=1234)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("dim", DIMS)
def test_different_seeds_give_different_samples(dim):
    first = draw(dim, size=200, seed=1)
    second = draw(dim, size=200, seed=2)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("dim", DIMS)
def test_seed_sequence_generator_samples_unit_sphere(dim):
    coord = RNG(seed=5, seed_sequence=True).sample_sphere(dim, size=500)
    assert coord.shape == (dim, 500)
    np.testing.assert_allclose(np.linalg.norm(coord, axis=0), 1.0, atol=1e-10)


# LOOKS WRONG: "d-dimensional sphere" with dim coordinates per point, I would expect "sphere in d-dimensional space" (the (d-1)-sphere), because a d-dimensional sphere needs d+1 coordinates.
# NOT SETTLED: the return shape for size=None is not given; should it be (dim,) or (dim, 1)?
