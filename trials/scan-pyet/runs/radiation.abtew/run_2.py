import numpy as np
import pandas as pd
import pytest

from pyet.radiation import abtew

# PE = k * Rs / lambda, with Rs in MJ m-2 d-1 and lambda in MJ kg-1,
# giving kg m-2 d-1, which equals mm d-1.
# lambda = 2.501 - 0.002361 * T (FAO-56, Annex 3, Eq. 3-1).
# rel=2e-3 allows for small differences between published lambda(T) formulas.
REL = 2e-3


def series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected, rtol=REL)


def test_default_coefficient_at_20_degrees():
    # lambda = 2.501 - 0.002361*20 = 2.45378
    # PE = 0.53*15 / 2.45378 = 7.95 / 2.45378 = 3.239899
    check(abtew(series([20.0]), series([15.0])), [3.239899])


def test_values_over_a_range_of_temperature_and_radiation():
    tmean = series([0.0, 10.0, 20.0, 30.0])
    rs = series([10.0, 5.0, 15.0, 25.0])
    expected = [
        2.119152,  # 0.53*10 / 2.501   = 5.30 / 2.501
        1.069674,  # 0.53*5  / 2.47739 = 2.65 / 2.47739
        3.239899,  # 0.53*15 / 2.45378 = 7.95 / 2.45378
        5.452293,  # 0.53*25 / 2.43017 = 13.25 / 2.43017
    ]
    check(abtew(tmean, rs), expected)


@pytest.mark.parametrize(
    "k, expected",
    [
        (1.0, 6.113018),  # 1.0*15 / 2.45378
        (0.6, 3.667811),  # 0.6*15 / 2.45378 = 9 / 2.45378
        (0.53, 3.239899),  # 0.53*15 / 2.45378
    ],
)
def test_custom_coefficient(k, expected):
    check(abtew(series([20.0]), series([15.0]), k=k), [expected])


def test_result_is_proportional_to_radiation():
    result = abtew(series([20.0, 20.0]), series([8.0, 16.0]))
    # PE is linear in Rs with no intercept, so doubling Rs doubles PE
    assert result.iloc[1] == pytest.approx(2 * result.iloc[0], rel=1e-10)


def test_returns_series_with_input_index():
    tmean = series([10.0, 20.0, 30.0])
    result = abtew(tmean, series([5.0, 15.0, 25.0]))
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_negative_values_are_clipped_by_default():
    result = abtew(series([20.0, 20.0]), series([-2.0, 15.0]))
    # first: 0.53*(-2) / 2.45378 < 0, so 0; second: 7.95 / 2.45378 = 3.239899
    check(result, [0.0, 3.239899])


def test_negative_values_are_kept_without_clipping():
    result = abtew(series([20.0]), series([-2.0]), clip_zero=False)
    # 0.53*(-2) / 2.45378 = -1.06 / 2.45378 = -0.431986
    check(result, [-0.431986])


# LOOKS WRONG: the docstring with `\frac` and `\lambda` is shown without an r prefix, I would expect r"""...""", because `\f` is otherwise read as a form feed and `\l` is an invalid escape.

# NOT SETTLED: lambda is not defined in the documentation; should it be computed from tmean (as these tests assume, using FAO-56 Eq. 3-1) or fixed at 2.45 MJ kg-1, and which formula is intended?
