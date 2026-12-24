import numpy as np
import pandas as pd
import pytest

from pyet.radiation import abtew

# Equation: PE = k * Rs / lambda
# lambda is the latent heat of vaporization [MJ kg-1] at air temperature T,
# FAO-56 (Allen et al., 1998), Annex 3, eq. 3-1: lambda = 2.501 - 0.002361 * T
# Units: [MJ m-2 d-1] / [MJ kg-1] = [kg m-2 d-1] = [mm d-1]

REL = 1e-4


def series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(
    "tmean, rs, expected",
    [
        # lambda = 2.501 - 0 = 2.501; 0.53 * 10 / 2.501 = 2.119152
        (0.0, 10.0, 2.119152),
        # lambda = 2.501 - 0.04722 = 2.45378; 0.53 * 15 / 2.45378 = 3.239899
        (20.0, 15.0, 3.239899),
        # lambda = 2.501 - 0.07083 = 2.43017; 0.53 * 25 / 2.43017 = 5.452294
        (30.0, 25.0, 5.452294),
        # lambda = 2.501 + 0.02361 = 2.52461; 0.53 * 5 / 2.52461 = 1.049667
        (-10.0, 5.0, 1.049667),
    ],
)
def test_default_coefficient_matches_equation(tmean, rs, expected):
    result = abtew(series([tmean]), series([rs]))
    assert result.iloc[0] == pytest.approx(expected, rel=REL)


def test_custom_coefficient():
    # 1.0 * 15 / 2.45378 = 6.113018
    result = abtew(series([20.0]), series([15.0]), k=1.0)
    assert result.iloc[0] == pytest.approx(6.113018, rel=REL)


def test_multi_day_series_is_elementwise_and_keeps_index():
    tmean = series([0.0, 20.0, 30.0])
    rs = series([10.0, 15.0, 25.0])
    result = abtew(tmean, rs)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # Same arithmetic as the single-value cases above
    np.testing.assert_allclose(
        result.to_numpy(), [2.119152, 3.239899, 5.452294], rtol=REL
    )


def test_negative_values_clipped_by_default():
    result = abtew(series([20.0, 20.0]), series([-5.0, 15.0]))
    # first: 0.53 * -5 / 2.45378 = -1.079966, clipped to 0
    # second: 0.53 * 15 / 2.45378 = 3.239899
    np.testing.assert_allclose(result.to_numpy(), [0.0, 3.239899], rtol=REL)


def test_negative_values_kept_when_clip_zero_false():
    result = abtew(series([20.0]), series([-5.0]), clip_zero=False)
    # 0.53 * -5 / 2.45378 = -1.079966
    assert result.iloc[0] == pytest.approx(-1.079966, rel=REL)


def test_missing_radiation_stays_missing():
    result = abtew(series([20.0, 20.0]), series([np.nan, 15.0]))
    # NaN is not a negative value, so it must not be replaced by 0
    assert np.isnan(result.iloc[0])
    # 0.53 * 15 / 2.45378 = 3.239899
    assert result.iloc[1] == pytest.approx(3.239899, rel=REL)


def test_inputs_are_not_modified():
    tmean = series([20.0])
    rs = series([-5.0])
    abtew(tmean, rs)
    assert tmean.iloc[0] == 20.0
    assert rs.iloc[0] == -5.0


# LOOKS WRONG: the docstring containing \frac and \lambda is shown without an r prefix, I would expect a raw string, because otherwise \f becomes a form feed and \l is an invalid escape.
