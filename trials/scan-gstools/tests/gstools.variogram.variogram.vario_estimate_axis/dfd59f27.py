import numpy as np
import pytest

from gstools.variogram.variogram import vario_estimate_axis


def cressie(abs_diffs):
    # 0.5 * (mean |d|^0.5)^4 / (0.457 + 0.494 / N + 0.045 / N^2)
    n = len(abs_diffs)
    mean_root = sum(d**0.5 for d in abs_diffs) / n
    return 0.5 * mean_root**4 / (0.457 + 0.494 / n + 0.045 / n**2)


def check(result, expected):
    result = np.asarray(result)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)


FIELD_1D = np.array([1.0, 3.0, 2.0, 6.0, 5.0])
EXPECTED_1D = [
    0.0,  # lag 0: every point paired with itself
    2.75,  # lag 1: (4 + 1 + 16 + 1) / (2 * 4) = 22 / 8
    19 / 6,  # lag 2: (1 + 9 + 9) / (2 * 3)
    7.25,  # lag 3: (25 + 4) / (2 * 2)
    8.0,  # lag 4: 16 / (2 * 1)
]


def test_matheron_1d_default():
    check(vario_estimate_axis(FIELD_1D), EXPECTED_1D)


def test_matheron_1d_explicit_arguments():
    result = vario_estimate_axis(
        FIELD_1D, direction=0, estimator="matheron", no_data=np.nan
    )
    check(result, EXPECTED_1D)


def test_constant_field_is_zero():
    # all differences are 0
    check(vario_estimate_axis(np.full(4, 7.0)), [0.0, 0.0, 0.0, 0.0])


def test_cressie_1d():
    field = np.array([0.0, 1.0, 5.0, 14.0])
    expected = [
        0.0,  # lag 0: all differences are 0
        # lag 1: |d| = 1, 4, 9; roots 1, 2, 3; mean 2; N = 3
        0.5 * 16 / (0.457 + 0.494 / 3 + 0.045 / 9),
        # lag 2: |d| = 5, 13; N = 2
        cressie([5, 13]),
        # lag 3: |d| = 14; N = 1; 0.5 * 14^2 / (0.457 + 0.494 + 0.045)
        98 / 0.996,
    ]
    check(vario_estimate_axis(field, estimator="cressie"), expected)


FIELD_2D = np.array([[1.0, 2.0], [4.0, 8.0], [9.0, 7.0]])


@pytest.mark.parametrize("direction", ["x", 0])
def test_matheron_2d_first_axis(direction):
    expected = [
        0.0,
        71 / 8,  # lag 1: (9 + 25 + 36 + 1) / (2 * 4)
        89 / 4,  # lag 2: (64 + 25) / (2 * 2)
    ]
    check(vario_estimate_axis(FIELD_2D, direction=direction), expected)


@pytest.mark.parametrize("direction", ["y", 1])
def test_matheron_2d_second_axis(direction):
    expected = [
        0.0,
        3.5,  # lag 1: (1 + 16 + 4) / (2 * 3) = 21 / 6
    ]
    check(vario_estimate_axis(FIELD_2D, direction=direction), expected)


def test_cressie_2d_pools_all_lines():
    expected = [
        0.0,
        cressie([3, 5, 6, 1]),  # lag 1: both columns, N = 4
        cressie([8, 5]),  # lag 2: both columns, N = 2
    ]
    result = vario_estimate_axis(FIELD_2D, direction="x", estimator="cressie")
    check(result, expected)


@pytest.mark.parametrize("direction", ["z", 2])
def test_matheron_3d_third_axis(direction):
    field = np.array(
        [
            [[0.0, 1.0, 3.0], [0.0, 2.0, 6.0]],
            [[0.0, 3.0, 9.0], [0.0, 4.0, 12.0]],
        ]
    )
    expected = [
        0.0,
        150 / 16,  # lag 1: (1+4 + 4+16 + 9+36 + 16+64) / (2 * 8)
        270 / 8,  # lag 2: (9 + 36 + 81 + 144) / (2 * 4)
    ]
    check(vario_estimate_axis(field, direction=direction), expected)


EXPECTED_MISSING = [
    0.0,
    1.25,  # lag 1: valid d = 2, -1; (4 + 1) / (2 * 2)
    4.5,  # lag 2: valid d = 3; 9 / (2 * 1)
    7.25,  # lag 3: d = 5, 2; (25 + 4) / (2 * 2)
    8.0,  # lag 4: d = 4; 16 / 2
]


def test_nan_is_missing_by_default():
    field = np.array([1.0, 3.0, np.nan, 6.0, 5.0])
    check(vario_estimate_axis(field), EXPECTED_MISSING)


def test_custom_no_data_value():
    field = np.array([1.0, 3.0, -999.0, 6.0, 5.0])
    check(vario_estimate_axis(field, no_data=-999.0), EXPECTED_MISSING)


def test_masked_array():
    field = np.ma.array(
        [1.0, 3.0, 100.0, 6.0, 5.0],
        mask=[False, False, True, False, False],
    )
    check(vario_estimate_axis(field), EXPECTED_MISSING)


def test_cressie_missing_data_reduces_pair_count():
    field = np.array([0.0, 1.0, np.nan, 5.0, 14.0])
    expected = [
        0.0,
        # lag 1: valid |d| = 1, 9; mean root 2; N = 2
        8 / (0.457 + 0.494 / 2 + 0.045 / 4),
        # lag 2: valid |d| = 4; N = 1; 0.5 * 2^4 / 0.996
        8 / 0.996,
        cressie([5, 13]),  # lag 3: N = 2
        98 / 0.996,  # lag 4: |d| = 14; N = 1
    ]
    check(vario_estimate_axis(field, estimator="cressie"), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_returns_double_precision(dtype):
    result = vario_estimate_axis(FIELD_1D.astype(dtype))
    assert result.dtype == np.float64
    check(result, EXPECTED_1D)


# NOT SETTLED: a lag whose pairs all involve missing values has N = 0, so should its entry be 0, NaN or masked?
