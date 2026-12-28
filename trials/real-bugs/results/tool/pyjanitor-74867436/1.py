import numpy as np
import pandas as pd
import pytest

from janitor.math import z_score


def test_documented_example():
    s = pd.Series([0, 1, 3], name="numbers")
    result = z_score(s)
    # mean = 4/3; sample var = (16/9 + 1/9 + 25/9) / 2 = 7/3
    expected = pd.Series(
        [
            (-4 / 3) / np.sqrt(7 / 3),  # (0 - 4/3) / std = -0.872872
            (-1 / 3) / np.sqrt(7 / 3),  # (1 - 4/3) / std = -0.218218
            (5 / 3) / np.sqrt(7 / 3),  # (3 - 4/3) / std = 1.091089
        ],
        name="numbers",
    )
    pd.testing.assert_series_equal(result, expected)


def test_uses_sample_standard_deviation():
    s = pd.Series([2.0, 4.0, 6.0])
    result = z_score(s)
    # mean = 4; s.std() = sqrt((4 + 0 + 4) / 2) = 2
    # z = (-2/2, 0/2, 2/2)
    np.testing.assert_allclose(result.to_numpy(), [-1.0, 0.0, 1.0])


def test_preserves_index_and_name():
    s = pd.Series([10.0, 30.0, 20.0], index=["c", "a", "b"], name="x")
    result = z_score(s)
    # mean = 20; std = sqrt((100 + 100 + 0) / 2) = 10
    # z = (-10/10, 10/10, 0/10)
    expected = pd.Series([-1.0, 1.0, 0.0], index=["c", "a", "b"], name="x")
    pd.testing.assert_series_equal(result, expected)


def test_negative_values():
    s = pd.Series([-5.0, -3.0, -1.0, 1.0, 3.0])
    result = z_score(s)
    # mean = -1; var = (16 + 4 + 0 + 4 + 16) / 4 = 10
    # z = (-4, -2, 0, 2, 4) / sqrt(10)
    expected = np.array([-4.0, -2.0, 0.0, 2.0, 4.0]) / np.sqrt(10)
    np.testing.assert_allclose(result.to_numpy(), expected, atol=1e-12)


def test_missing_value_follows_series_mean_and_std():
    s = pd.Series([1.0, np.nan, 3.0, 5.0])
    result = z_score(s)
    # s.mean() skips NaN: (1 + 3 + 5) / 3 = 3
    # s.std() skips NaN: sqrt((4 + 0 + 4) / 2) = 2
    # z = (-2/2, NaN, 0/2, 2/2)
    expected = pd.Series([-1.0, np.nan, 0.0, 1.0])
    pd.testing.assert_series_equal(result, expected)


def test_saves_moments_under_default_keys():
    s = pd.Series([0, 1, 3])
    moments = {}
    z_score(s, moments_dict=moments)
    assert set(moments) == {"mean", "std"}
    # mean = (0 + 1 + 3) / 3 = 4/3
    assert moments["mean"] == pytest.approx(4 / 3)
    # std = sqrt(7/3) = 1.527525
    assert moments["std"] == pytest.approx(np.sqrt(7 / 3))


def test_saves_moments_under_custom_keys():
    s = pd.Series([2.0, 4.0, 6.0])
    moments = {}
    z_score(s, moments_dict=moments, keys=("center", "spread"))
    assert set(moments) == {"center", "spread"}
    # mean = 12 / 3 = 4
    assert moments["center"] == pytest.approx(4.0)
    # std = sqrt(8 / 2) = 2
    assert moments["spread"] == pytest.approx(2.0)


def test_saving_moments_keeps_other_entries():
    s = pd.Series([2.0, 4.0, 6.0])
    moments = {"other": 99}
    z_score(s, moments_dict=moments)
    assert moments["other"] == 99
    # mean = 4
    assert moments["mean"] == pytest.approx(4.0)
    # std = 2
    assert moments["std"] == pytest.approx(2.0)


def test_return_value_is_same_when_saving_moments():
    s = pd.Series([2.0, 4.0, 6.0])
    result = z_score(s, moments_dict={})
    # (s - 4) / 2 = (-1, 0, 1)
    pd.testing.assert_series_equal(result, pd.Series([-1.0, 0.0, 1.0]))
