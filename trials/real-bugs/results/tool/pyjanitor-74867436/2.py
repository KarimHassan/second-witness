import numpy as np
import pandas as pd
import pytest

import janitor  # noqa: F401  (the documented example calls s.z_score())
from janitor.math import z_score


def test_documented_example():
    s = pd.Series([0, 1, 3], name="numbers")
    # mean = 4/3; sample var = (16/9 + 1/9 + 25/9) / 2 = 7/3; std = sqrt(7/3)
    # z = (-4/3, -1/3, 5/3) / sqrt(7/3)
    expected = pd.Series(
        [
            (-4 / 3) / np.sqrt(7 / 3),  # -0.872872
            (-1 / 3) / np.sqrt(7 / 3),  # -0.218218
            (5 / 3) / np.sqrt(7 / 3),  # 1.091089
        ],
        name="numbers",
    )
    pd.testing.assert_series_equal(z_score(s), expected)


def test_method_call_as_in_example():
    s = pd.Series([0, 1, 3], name="numbers")
    # same arithmetic as the documented example: (x - 4/3) / sqrt(7/3)
    expected = pd.Series(
        [-4 / 3 / np.sqrt(7 / 3), -1 / 3 / np.sqrt(7 / 3), 5 / 3 / np.sqrt(7 / 3)],
        name="numbers",
    )
    pd.testing.assert_series_equal(s.z_score(), expected)


def test_uses_sample_standard_deviation():
    s = pd.Series([2.0, 4.0])
    # mean = 3; sample std = sqrt((1 + 1) / 1) = sqrt(2)
    # z = (-1/sqrt(2), 1/sqrt(2))
    expected = pd.Series([-1 / np.sqrt(2), 1 / np.sqrt(2)])
    pd.testing.assert_series_equal(z_score(s), expected)


def test_preserves_index_order_and_name():
    s = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"], name="x")
    # mean = 20; sample std = sqrt((100 + 100 + 0) / 2) = 10
    # z = (10/10, -10/10, 0/10)
    expected = pd.Series([1.0, -1.0, 0.0], index=["c", "a", "b"], name="x")
    pd.testing.assert_series_equal(z_score(s), expected)


def test_negative_values():
    s = pd.Series([-5.0, -3.0, -1.0])
    # mean = -3; sample std = sqrt((4 + 0 + 4) / 2) = 2
    # z = (-2/2, 0/2, 2/2)
    expected = pd.Series([-1.0, 0.0, 1.0])
    pd.testing.assert_series_equal(z_score(s), expected)


def test_missing_value_follows_series_mean_and_std():
    s = pd.Series([1.0, np.nan, 3.0, 5.0])
    # s.mean() skips NaN: (1 + 3 + 5) / 3 = 3
    # s.std() skips NaN: sqrt((4 + 0 + 4) / 2) = 2
    # z = (-2/2, NaN, 0/2, 2/2)
    expected = pd.Series([-1.0, np.nan, 0.0, 1.0])
    pd.testing.assert_series_equal(z_score(s), expected)


def test_saves_moments_under_default_keys():
    moments = {}
    z_score(pd.Series([0, 1, 3]), moments_dict=moments)
    assert set(moments) == {"mean", "std"}
    # mean = (0 + 1 + 3) / 3 = 4/3
    assert moments["mean"] == pytest.approx(4 / 3)
    # std = sqrt((16/9 + 1/9 + 25/9) / 2) = sqrt(7/3)
    assert moments["std"] == pytest.approx(np.sqrt(7 / 3))


def test_saves_moments_under_custom_keys():
    moments = {}
    z_score(
        pd.Series([10.0, 20.0, 30.0]),
        moments_dict=moments,
        keys=("center", "spread"),
    )
    assert set(moments) == {"center", "spread"}
    # mean = 60 / 3 = 20
    assert moments["center"] == pytest.approx(20.0)
    # std = sqrt((100 + 0 + 100) / 2) = 10
    assert moments["spread"] == pytest.approx(10.0)


def test_saving_moments_keeps_other_entries():
    moments = {"other": 7}
    z_score(pd.Series([10.0, 20.0, 30.0]), moments_dict=moments)
    assert moments["other"] == 7
    # mean = 60 / 3 = 20
    assert moments["mean"] == pytest.approx(20.0)
    # std = sqrt((100 + 0 + 100) / 2) = 10
    assert moments["std"] == pytest.approx(10.0)


def test_moments_dict_does_not_change_result():
    s = pd.Series([10.0, 20.0, 30.0])
    # mean = 20; std = 10; z = (-10/10, 0/10, 10/10)
    expected = pd.Series([-1.0, 0.0, 1.0])
    pd.testing.assert_series_equal(z_score(s, moments_dict={}), expected)
