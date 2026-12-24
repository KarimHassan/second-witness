import numpy as np
import pytest

from windpowerlib.wind_speed import logarithmic_profile


def test_upward_extrapolation_without_obstacles():
    result = logarithmic_profile(np.array([4.0, 6.0, 10.0]), 10.0, 100.0, 0.1)
    # ln(100/0.1) / ln(10/0.1) = ln(1000) / ln(100) = 3/2
    # [4*1.5, 6*1.5, 10*1.5] = [6, 9, 15]
    np.testing.assert_allclose(result, np.array([6.0, 9.0, 15.0]))


def test_downward_extrapolation():
    result = logarithmic_profile(np.array([9.0, 15.0]), 100.0, 10.0, 0.1)
    # ln(10/0.1) / ln(100/0.1) = ln(100) / ln(1000) = 2/3
    # [9*2/3, 15*2/3] = [6, 10]
    np.testing.assert_allclose(result, np.array([6.0, 10.0]))


def test_non_decadic_heights():
    result = logarithmic_profile(np.array([5.0]), 10.0, 80.0, 0.03)
    # 5 * ln(80/0.03) / ln(10/0.03)
    # = 5 * ln(2666.6667) / ln(333.3333)
    expected = 5.0 * np.log(80.0 / 0.03) / np.log(10.0 / 0.03)
    np.testing.assert_allclose(result, np.array([expected]))


def test_obstacle_height_offsets_both_heights():
    result = logarithmic_profile(
        np.array([4.0, 8.0]), 17.0, 107.0, 0.1, obstacle_height=10.0
    )
    # d = 0.7*10 = 7
    # ln((107-7)/0.1) / ln((17-7)/0.1) = ln(1000) / ln(100) = 3/2
    # [4*1.5, 8*1.5] = [6, 12]
    np.testing.assert_allclose(result, np.array([6.0, 12.0]))


def test_obstacle_taller_than_measurement_height_but_offset_below_it():
    result = logarithmic_profile(
        np.array([5.0]), 10.0, 100.0, 0.5, obstacle_height=12.0
    )
    # d = 0.7*12 = 8.4
    # 5 * ln((100-8.4)/0.5) / ln((10-8.4)/0.5)
    # = 5 * ln(183.2) / ln(3.2)
    expected = 5.0 * np.log(183.2) / np.log(3.2)
    np.testing.assert_allclose(result, np.array([expected]))


def test_default_obstacle_height_is_zero():
    wind_speed = np.array([3.0, 7.0])
    result = logarithmic_profile(wind_speed, 2.0, 8.0, 0.5)
    # d = 0; ln(8/0.5) / ln(2/0.5) = ln(16) / ln(4) = 2
    # [3*2, 7*2] = [6, 14]
    np.testing.assert_allclose(result, np.array([6.0, 14.0]))


def test_array_roughness_length_is_applied_elementwise():
    result = logarithmic_profile(
        np.array([4.0, 4.0]), 10.0, 100.0, np.array([0.1, 1.0])
    )
    # z0=0.1: 4 * ln(1000)/ln(100) = 4 * 3/2 = 6
    # z0=1.0: 4 * ln(100)/ln(10) = 4 * 2 = 8
    np.testing.assert_allclose(result, np.array([6.0, 8.0]))


def test_same_height_returns_input():
    result = logarithmic_profile(
        np.array([2.5, 11.0]), 50.0, 50.0, 0.2, obstacle_height=5.0
    )
    # d = 3.5; ln((50-3.5)/0.2) / ln((50-3.5)/0.2) = 1
    np.testing.assert_allclose(result, np.array([2.5, 11.0]))


@pytest.mark.parametrize("scale", [0.001, 100.0])
def test_result_independent_of_common_length_unit(scale):
    result = logarithmic_profile(
        np.array([4.0]),
        17.0 * scale,
        107.0 * scale,
        0.1 * scale,
        obstacle_height=10.0 * scale,
    )
    # scale cancels: ln((107-7)/0.1) / ln((17-7)/0.1) = 3/2; 4*1.5 = 6
    np.testing.assert_allclose(result, np.array([6.0]))


# LOOKS WRONG: "Set `obstacle_height` to zero for widespread obstacles" is stated, but I would expect zero when there are no widespread obstacles, because the offset d = 0.7 * obstacle_height exists to account for widespread, dense obstacles.
