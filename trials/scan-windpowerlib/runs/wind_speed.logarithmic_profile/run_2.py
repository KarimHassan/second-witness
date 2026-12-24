import numpy as np
import pytest

from windpowerlib.wind_speed import logarithmic_profile


def test_upscaling_without_obstacles():
    # ln(100/0.1) / ln(10/0.1) = ln(1000) / ln(100) = 3/2
    # [4, 5, 10] * 1.5 = [6, 7.5, 15]
    result = logarithmic_profile(np.array([4.0, 5.0, 10.0]), 10, 100, 0.1)
    np.testing.assert_allclose(result, [6.0, 7.5, 15.0], rtol=1e-12)


def test_non_integer_log_ratio():
    # ln(100/0.15) = 6.502290; ln(10/0.15) = 4.199705
    # ratio = 1.548273; 5 * 1.548273 = 7.741365
    result = logarithmic_profile(np.array([5.0]), 10, 100, 0.15)
    np.testing.assert_allclose(result, [7.741365], rtol=1e-5)


def test_downscaling_to_lower_height():
    # ln(10/0.1) / ln(100/0.1) = 2/3; 9 * 2/3 = 6
    result = logarithmic_profile(np.array([9.0]), 100, 10, 0.1)
    np.testing.assert_allclose(result, [6.0], rtol=1e-12)


def test_same_height_returns_input():
    # ln(80/0.2) / ln(80/0.2) = 1
    wind_speed = np.array([0.0, 3.5, 12.0])
    result = logarithmic_profile(wind_speed, 80, 80, 0.2)
    np.testing.assert_allclose(result, [0.0, 3.5, 12.0], rtol=1e-12)


def test_obstacle_height_offsets_both_heights():
    # d = 0.7 * 10 = 7
    # ln((107 - 7)/0.1) / ln((17 - 7)/0.1) = ln(1000) / ln(100) = 3/2
    # 8 * 1.5 = 12
    result = logarithmic_profile(np.array([8.0]), 17, 107, 0.1,
                                 obstacle_height=10)
    np.testing.assert_allclose(result, [12.0], rtol=1e-12)


def test_larger_obstacle_height():
    # d = 0.7 * 20 = 14
    # ln((1014 - 14)/0.1) / ln((24 - 14)/0.1) = ln(10000) / ln(100) = 2
    # 3 * 2 = 6
    result = logarithmic_profile(np.array([3.0]), 24, 1014, 0.1,
                                 obstacle_height=20)
    np.testing.assert_allclose(result, [6.0], rtol=1e-12)


def test_default_obstacle_height_is_zero():
    # d = 0: ln(100/0.01) / ln(10/0.01) = ln(10^4) / ln(10^3) = 4/3
    # 6 * 4/3 = 8
    default = logarithmic_profile(np.array([6.0]), 10, 100, 0.01)
    explicit = logarithmic_profile(np.array([6.0]), 10, 100, 0.01,
                                   obstacle_height=0.0)
    np.testing.assert_allclose(default, [8.0], rtol=1e-12)
    np.testing.assert_allclose(explicit, [8.0], rtol=1e-12)


def test_array_roughness_length_is_applied_elementwise():
    # z0 = 0.1:  ln(1000)/ln(100) = 3/2; 6 * 3/2 = 9
    # z0 = 0.01: ln(10^4)/ln(10^3) = 4/3; 6 * 4/3 = 8
    result = logarithmic_profile(np.array([6.0, 6.0]), 10, 100,
                                 np.array([0.1, 0.01]))
    np.testing.assert_allclose(result, [9.0, 8.0], rtol=1e-12)


def test_consistent_length_units_give_same_result():
    # metres: ratio = ln(1000)/ln(100) = 3/2 with d = 7; 4 * 1.5 = 6
    # centimetres: all lengths * 100, so the ratios h/z0 are unchanged
    in_m = logarithmic_profile(np.array([4.0]), 17, 107, 0.1,
                               obstacle_height=10)
    in_cm = logarithmic_profile(np.array([4.0]), 1700, 10700, 10.0,
                                obstacle_height=1000)
    np.testing.assert_allclose(in_m, [6.0], rtol=1e-12)
    np.testing.assert_allclose(in_cm, [6.0], rtol=1e-12)


def test_input_array_is_not_modified():
    wind_speed = np.array([4.0, 5.0])
    logarithmic_profile(wind_speed, 10, 100, 0.1)
    np.testing.assert_array_equal(wind_speed, [4.0, 5.0])


# LOOKS WRONG: "Set `obstacle_height` to zero for widespread obstacles" is stated, I would expect zero for non-widespread (isolated or no) obstacles, because the offset d = 0.7 * obstacle_height exists to account for widespread obstacles.
