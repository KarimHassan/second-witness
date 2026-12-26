import numpy as np
import pytest

from gstools.transform.array import array_to_uniform

# Standard normal CDF values: Phi(z) = (1 + erf(z / sqrt(2))) / 2
PHI_0 = 0.5
PHI_HALF = 0.6914624612740131  # Phi(0.5)
PHI_1 = 0.8413447460685429  # Phi(1)
PHI_2 = 0.9772498680518208  # Phi(2)
Z_975 = 1.959963984540054  # Phi(Z_975) = 0.975


def test_standard_normal_values_on_unit_interval():
    field = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    result = array_to_uniform(field, mean=0.0, var=1.0)
    expected = np.array(
        [
            1.0 - PHI_2,  # 1 - 0.977249868 = 0.022750132
            1.0 - PHI_1,  # 1 - 0.841344746 = 0.158655254
            PHI_0,  # 0.5
            PHI_1,  # 0.841344746
            PHI_2,  # 0.977249868
        ]
    )
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_known_quantiles():
    field = np.array([-Z_975, Z_975])
    result = array_to_uniform(field, mean=0.0, var=1.0)
    # Phi(-1.959964) = 0.025, Phi(1.959964) = 0.975
    np.testing.assert_allclose(result, [0.025, 0.975], rtol=1e-10)


def test_given_mean_and_variance_are_used():
    field = np.array([1.0, 3.0, 5.0, 7.0])
    result = array_to_uniform(field, mean=3.0, var=4.0)
    # z = (x - 3) / sqrt(4) = [-1, 0, 1, 2]
    expected = [1.0 - PHI_1, PHI_0, PHI_1, PHI_2]
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_custom_bounds():
    field = np.array([-1.0, 0.0, 1.0])
    result = array_to_uniform(field, mean=0.0, var=1.0, low=2.0, high=6.0)
    expected = [
        2.0 + 4.0 * (1.0 - PHI_1),  # 2 + 4 * 0.158655254 = 2.634621016
        4.0,  # 2 + 4 * 0.5
        2.0 + 4.0 * PHI_1,  # 2 + 4 * 0.841344746 = 5.365378984
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_negative_bounds():
    field = np.array([0.0, 1.0])
    result = array_to_uniform(field, mean=0.0, var=1.0, low=-5.0, high=-1.0)
    expected = [
        -3.0,  # -5 + 4 * 0.5
        -5.0 + 4.0 * PHI_1,  # -5 + 3.365378984 = -1.634621016
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_calculated_mean_with_given_variance():
    field = np.array([8.0, 10.0, 12.0])
    result = array_to_uniform(field, var=4.0)
    # mean = (8 + 10 + 12) / 3 = 10, z = (x - 10) / 2 = [-1, 0, 1]
    expected = [1.0 - PHI_1, PHI_0, PHI_1]
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_given_mean_is_not_replaced_by_sample_mean():
    field = np.array([1.0, 2.0])
    result = array_to_uniform(field, mean=0.0, var=4.0)
    # z = x / 2 = [0.5, 1.0]
    np.testing.assert_allclose(result, [PHI_HALF, PHI_1], rtol=1e-10)


def test_calculated_statistics_map_mean_to_midpoint_and_are_symmetric():
    field = np.array([1.0, 4.0, 5.0, 6.0, 9.0])
    result = array_to_uniform(field, low=10.0, high=20.0)
    # mean = 25 / 5 = 5, so x = 5 maps to 10 + 10 * 0.5 = 15
    assert result[2] == pytest.approx(15.0)
    # Phi(z) + Phi(-z) = 1, so mirrored points sum to low + high = 30
    assert result[0] + result[4] == pytest.approx(30.0)
    assert result[1] + result[3] == pytest.approx(30.0)


def test_calculated_statistics_ignore_shift_and_positive_scale():
    field = np.array([-1.3, -0.2, 0.4, 0.9, 2.5])
    # (a*x + b - mean) / std is unchanged for a > 0
    np.testing.assert_allclose(
        array_to_uniform(7.0 * field - 3.0),
        array_to_uniform(field),
        rtol=1e-10,
    )


def test_output_is_increasing_and_within_bounds():
    field = np.linspace(-4.0, 4.0, 101)
    result = array_to_uniform(field, mean=0.0, var=1.0, low=-2.0, high=3.0)
    assert np.all(np.diff(result) > 0)
    assert np.all(result > -2.0)
    assert np.all(result < 3.0)


def test_multidimensional_shape_and_values():
    field = np.array([[-1.0, 0.0], [1.0, 2.0]])
    result = array_to_uniform(field, mean=0.0, var=1.0)
    assert result.shape == (2, 2)
    expected = [[1.0 - PHI_1, PHI_0], [PHI_1, PHI_2]]
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_normal_samples_become_uniform():
    rng = np.random.default_rng(12345)
    field = rng.normal(loc=3.0, scale=2.0, size=100_000)
    result = array_to_uniform(field, mean=3.0, var=4.0, low=1.0, high=5.0)
    counts, _ = np.histogram(result, bins=10, range=(1.0, 5.0))
    # each of 10 equal bins should hold a fraction of 1 / 10 = 0.1
    np.testing.assert_allclose(counts / field.size, 0.1, atol=0.005)
    # uniform mean = (1 + 5) / 2 = 3
    assert result.mean() == pytest.approx(3.0, abs=0.02)
    # uniform variance = (5 - 1)**2 / 12 = 4 / 3
    assert result.var() == pytest.approx(4.0 / 3.0, abs=0.02)


# NOT SETTLED: When var is None, the variance formula is not stated; should it be the population variance (ddof=0) or the sample variance (ddof=1)?
