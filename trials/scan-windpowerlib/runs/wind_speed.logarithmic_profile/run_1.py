import numpy as np
import pytest

from windpowerlib.wind_speed import logarithmic_profile


def test_upward_extrapolation_without_obstacles():
    result = logarithmic_profile(np.array([4.0, 6.0]), 10.0, 100.0, 0.1)
    # ln(100/0.1) / ln(10/0.1) = ln(1000) / ln(100) = 3/2
    # 4 * 1.5 = 6, 6 * 1.5 = 9
    np.testing.assert_allclose(result, np.array([6.0, 9.0]), rtol=1e-12)


def test_non_integer_log_ratio():
    result = logarithmic_profile(np.array([5.0]), 10.0, 100.0, 0.15)
    # ln(100/0.15) = ln(2000) - ln(3) = 7.6009025 - 1.0986123 = 6.5022902
    # ln(10/0.15) = ln(200) - ln(3) = 5.2983174 - 1.0986123 = 4.1997051
    # 5 * 6.5022902 / 4.1997051 = 7.741365
    np.testing.assert_allclose(result, np.array([7.741365]), rtol=1e-6)


def test_obstacle_height_offsets_both_heights():
    result = logarithmic_profile(
        np.array([4.0, 8.0]), 17.0, 107.0, 0.1, obstacle_height=10.0
    )
    # d = 0.7 * 10 = 7
    # ln((107-7)/0.1) / ln((17-7)/0.1) = ln(1000) / ln(100) = 3/2
    # 4 * 1.5 = 6, 8 * 1.5 = 12
    np.testing.assert_allclose(result, np.array([6.0, 12.0]), rtol=1e-12)


def test_explicit_zero_obstacle_height():
    result = logarithmic_profile(
        np.array([4.0]), 10.0, 100.0, 0.1, obstacle_height=0.0
    )
    # d = 0; 4 * ln(1000) / ln(100) = 4 * 1.5 = 6
    np.testing.assert_allclose(result, np.array([6.0]), rtol=1e-12)


def test_downward_extrapolation():
    result = logarithmic_profile(np.array([9.0]), 100.0, 10.0, 0.1)
    # 9 * ln(100) / ln(1000) = 9 * 2/3 = 6
    np.testing.assert_allclose(result, np.array([6.0]), rtol=1e-12)


def test_same_height_returns_input():
    wind_speed = np.array([3.0, 7.5, 12.0])
    result = logarithmic_profile(
        wind_speed, 50.0, 50.0, 0.2, obstacle_height=5.0
    )
    # numerator equals denominator, so the factor is 1
    np.testing.assert_allclose(
        result, np.array([3.0, 7.5, 12.0]), rtol=1e-12
    )


def test_array_roughness_length_is_applied_elementwise():
    result = logarithmic_profile(
        np.array([5.0, 5.0]), 10.0, 100.0, np.array([0.1, 1.0])
    )
    # z0 = 0.1: 5 * ln(1000) / ln(100) = 5 * 1.5 = 7.5
    # z0 = 1.0: 5 * ln(100) / ln(10) = 5 * 2 = 10
    np.testing.assert_allclose(result, np.array([7.5, 10.0]), rtol=1e-12)


@pytest.mark.parametrize("unit_factor", [100.0, 1000.0])
def test_result_independent_of_common_length_unit(unit_factor):
    result = logarithmic_profile(
        np.array([4.0]),
        17.0 * unit_factor,
        107.0 * unit_factor,
        0.1 * unit_factor,
        obstacle_height=10.0 * unit_factor,
    )
    # the unit cancels: 4 * ln(100/0.1) / ln(10/0.1) = 4 * 1.5 = 6
    np.testing.assert_allclose(result, np.array([6.0]), rtol=1e-12)


# LOOKS WRONG: "Set `obstacle_height` to zero for widespread obstacles", I would expect zero for widely scattered (sparse) obstacles, because the displacement height d = 0.7 * obstacle_height applies where obstacles are widespread and dense.
