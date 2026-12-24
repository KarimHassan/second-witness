import numpy as np
import pandas as pd
import pytest

from pyet.temperature import blaney_criddle

LAT = 0.8
PY = 0.27


def series(values, start="2001-06-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected, index):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-6, atol=1e-9)


def test_method_0_default_coefficients():
    tmean = series([0, 10, 20, 30])
    expected = [
        0.557296,  # -1.55 + 0.96 * 0.27 * 8.13
        1.749616,  # -1.55 + 0.96 * 0.27 * 12.73
        2.941936,  # -1.55 + 0.96 * 0.27 * 17.33
        4.134256,  # -1.55 + 0.96 * 0.27 * 21.93
    ]
    check(blaney_criddle(tmean, LAT, py=PY), expected, tmean.index)


def test_method_0_custom_coefficients():
    tmean = series([20])
    expected = [3.14701]  # -2.0 + 1.1 * 0.27 * 17.33
    result = blaney_criddle(tmean, LAT, a=-2.0, b=1.1, py=PY)
    check(result, expected, tmean.index)


def test_method_1_default_k():
    tmean = series([0, 10, 20, 30])
    expected = [
        1.426815,  # 0.65 * 0.27 * 8.13
        2.234115,  # 0.65 * 0.27 * 12.73
        3.041415,  # 0.65 * 0.27 * 17.33
        3.848715,  # 0.65 * 0.27 * 21.93
    ]
    check(blaney_criddle(tmean, LAT, py=PY, method=1), expected, tmean.index)


def test_method_1_custom_k():
    tmean = series([20])
    expected = [3.74328]  # 0.8 * 0.27 * 17.33
    result = blaney_criddle(tmean, LAT, k=0.8, py=PY, method=1)
    check(result, expected, tmean.index)


def test_py_series_is_applied_elementwise():
    tmean = series([10, 20])
    py = series([0.25, 0.30])
    expected = [
        2.068625,  # 0.65 * 0.25 * 12.73
        3.37935,  # 0.65 * 0.30 * 17.33
    ]
    result = blaney_criddle(tmean, LAT, py=py, method=1)
    check(result, expected, tmean.index)


def test_method_0_clips_negative_values_by_default():
    tmean = series([-10, 20])
    expected = [
        0.0,  # -1.55 + 0.96 * 0.27 * 3.53 = -0.635024, clipped
        2.941936,  # -1.55 + 0.96 * 0.27 * 17.33
    ]
    check(blaney_criddle(tmean, LAT, py=PY), expected, tmean.index)


def test_method_0_keeps_negative_values_without_clipping():
    tmean = series([-10])
    expected = [-0.635024]  # -1.55 + 0.96 * 0.27 * (0.46 * -10 + 8.13)
    result = blaney_criddle(tmean, LAT, py=PY, clip_zero=False)
    check(result, expected, tmean.index)


def test_method_1_clip_zero():
    tmean = series([-30])
    # 0.65 * 0.27 * (0.46 * -30 + 8.13) = -0.995085
    clipped = blaney_criddle(tmean, LAT, py=PY, method=1)
    raw = blaney_criddle(tmean, LAT, py=PY, method=1, clip_zero=False)
    check(clipped, [0.0], tmean.index)
    check(raw, [-0.995085], tmean.index)


def test_method_2_moderate_conditions():
    tmean = series([20])
    # k1 = 0.0043*40 - 8/12 - 1.41 = -1.904666667
    # bvar = 0.81917 - 0.163688 + 0.713666667 + 0.131298
    #        - 0.159157333 - 0.047736 = 1.293553333
    # PET = -1.904666667 + 1.293553333 * 4.6791
    expected = [4.147998735]
    result = blaney_criddle(
        tmean, LAT, py=PY, method=2, rhmin=40.0, n=8.0, nn=12.0, wind=2.0
    )
    check(result, expected, tmean.index)


def test_method_2_series_inputs():
    tmean = series([20, 10])
    rhmin = series([40, 60])
    n = series([8, 3])
    nn = series([12, 12])
    wind = series([2, 4])
    py = series([PY, PY])
    expected = [
        4.147998735,  # -1.904666667 + 1.293553333 * 4.6791
        # k1 = 0.258 - 0.25 - 1.41 = -1.402
        # bvar = 0.81917 - 0.245532 + 0.267625 + 0.262596
        #        - 0.089526 - 0.143208 = 0.871125
        1.592143738,  # -1.402 + 0.871125 * 3.4371
    ]
    result = blaney_criddle(
        tmean, LAT, py=py, method=2, rhmin=rhmin, n=n, nn=nn, wind=wind
    )
    check(result, expected, tmean.index)


def test_method_2_clip_zero():
    tmean = series([-10])
    kwargs = dict(py=PY, method=2, rhmin=90.0, n=1.0, nn=10.0, wind=1.0)
    # k1 = 0.387 - 0.1 - 1.41 = -1.123
    # bvar = 0.81917 - 0.368298 + 0.10705 + 0.065649
    #        - 0.0537156 - 0.053703 = 0.5161524
    # PET = -1.123 + 0.5161524 * 0.9531 = -0.63105515
    check(blaney_criddle(tmean, LAT, **kwargs), [0.0], tmean.index)
    raw = blaney_criddle(tmean, LAT, clip_zero=False, **kwargs)
    check(raw, [-0.63105515], tmean.index)


@pytest.mark.parametrize(
    "method, value",
    [
        (0, 3.008027397),  # -1.55 + 0.96 * (100/365) * 17.33
        (1, 3.086164384),  # 0.65 * (100/365) * 17.33
    ],
)
def test_default_py_at_equator(method, value):
    # At the equator every day has 12 daylight hours.
    # py = 100 * 12 / (365 * 12) = 100/365 in a non-leap year.
    tmean = series([20, 20, 20])
    result = blaney_criddle(tmean, 0.0, method=method)
    check(result, [value] * 3, tmean.index)


def test_default_py_sums_to_100_percent_over_a_year():
    tmean = series([20] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, LAT, method=1)
    py = result / (0.65 * 17.33)  # invert PET = k * py * (0.46*20 + 8.13)
    assert py.sum() == pytest.approx(100.0, rel=1e-3)


def test_default_py_is_larger_in_northern_summer():
    tmean = series([20] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, LAT, method=1)
    assert result.loc["2001-06-21"] > result.loc["2001-03-21"]
    assert result.loc["2001-03-21"] > result.loc["2001-12-21"]


# LOOKS WRONG: `lat` is documented as "optional", I would expect it to be described as required, because the signature gives it no default.

# NOT SETTLED: the annual daylight total behind a computed `py` is not defined for leap years or partial records; should it be the actual calendar year (366 days in leap years) or a fixed 365-day year?
