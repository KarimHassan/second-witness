import numpy as np
import pytest

from filterpy.kalman.sigma_points import MerweScaledSigmaPoints


@pytest.mark.parametrize(
    "n, expected",
    [
        (1, 3),       # 2*1 + 1 = 3
        (2, 5),       # 2*2 + 1 = 5
        (3, 7),       # 2*3 + 1 = 7
        (4, 9),       # 2*4 + 1 = 9
        (10, 21),     # 2*10 + 1 = 21
        (100, 201),   # 2*100 + 1 = 201
    ],
)
def test_num_sigmas_is_two_n_plus_one(n, expected):
    points = MerweScaledSigmaPoints(n, alpha=0.1, beta=2.0, kappa=0.0)
    assert points.num_sigmas() == expected


def test_num_sigmas_is_an_integer():
    points = MerweScaledSigmaPoints(4, alpha=0.1, beta=2.0, kappa=0.0)
    assert isinstance(points.num_sigmas(), (int, np.integer))


@pytest.mark.parametrize(
    "alpha, beta, kappa",
    [
        (1e-3, 2.0, 0.0),
        (0.5, 2.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.1, 2.0, -1.0),  # kappa = 3 - n = 3 - 4 = -1
        (0.3, 1.0, 5.0),
    ],
)
def test_num_sigmas_does_not_depend_on_scaling_parameters(alpha, beta, kappa):
    points = MerweScaledSigmaPoints(4, alpha=alpha, beta=beta, kappa=kappa)
    assert points.num_sigmas() == 9  # 2*4 + 1 = 9


@pytest.mark.parametrize("n", [1, 2, 5, 12])
def test_num_sigmas_matches_number_of_weights(n):
    points = MerweScaledSigmaPoints(n, alpha=0.1, beta=2.0, kappa=0.0)
    expected = 2 * n + 1  # one mean weight and one covariance weight per point
    assert points.num_sigmas() == expected
    assert len(points.Wm) == expected
    assert len(points.Wc) == expected


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_num_sigmas_matches_generated_sigma_points(n):
    points = MerweScaledSigmaPoints(n, alpha=0.1, beta=2.0, kappa=0.0)
    sigmas = np.asarray(points.sigma_points(np.zeros(n), np.eye(n)))
    count = points.num_sigmas()
    assert count == 2 * n + 1
    assert count in sigmas.shape
    assert sigmas.size == (2 * n + 1) * n  # 2n+1 points, each with n components


def test_num_sigmas_unchanged_by_repeated_calls_and_point_generation():
    points = MerweScaledSigmaPoints(3, alpha=0.1, beta=2.0, kappa=0.0)
    first = points.num_sigmas()
    points.sigma_points(np.array([1.0, -2.0, 3.0]), np.diag([1.0, 4.0, 9.0]))
    second = points.num_sigmas()
    assert first == 7   # 2*3 + 1 = 7
    assert second == 7  # 2*3 + 1 = 7


def test_num_sigmas_is_specific_to_each_instance():
    small = MerweScaledSigmaPoints(2, alpha=0.1, beta=2.0, kappa=0.0)
    large = MerweScaledSigmaPoints(7, alpha=0.1, beta=2.0, kappa=0.0)
    assert small.num_sigmas() == 5   # 2*2 + 1 = 5
    assert large.num_sigmas() == 15  # 2*7 + 1 = 15


# LOOKS WRONG: num_sigmas is "Number of sigma points for each variable in the state x", I would expect the total number of sigma points for the whole state, because the class states 2n+1 for an n-dimensional state, not per variable.
# LOOKS WRONG: kappa is documented as "default=0.0", I would expect the signature to read kappa=0.0, but the given __init__ has no default for it.
