import numpy as np
import pandas as pd
import pytest

from pyet.temperature import blaney_criddle

LAT = 0.8  # rad


def series(values, start="2001-06-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-6, atol=1e-8
    )


def test_method0_default_coefficients():
    tmean = series([10.0, 20.0, 30.0])
    result = blaney_criddle(tmean, LAT, py=0.3)
    # f = 0.3*(0.46*T+8.13) = [3.819, 5.199, 6.579]
    # PET = -1.55 + 0.96*f
    check(result, [2.11624, 3.44104, 4.76584])
    assert result.index.equals(tmean.index)


def test_method0_custom_coefficients():
    result = blaney_criddle(series([20.0]), LAT, a=1.0, b=2.0, py=0.3)
    # 1 + 2*5.199 = 11.398
    check(result, [11.398])


def test_method1_default_k():
    result = blaney_criddle(series([10.0, 20.0, 30.0]), LAT, py=0.3, method=1)
    # 0.65*[3.819, 5.199, 6.579]
    check(result, [2.48235, 3.37935, 4.27635])


def test_method1_custom_k():
    result = blaney_criddle(series([20.0]), LAT, k=0.8, py=0.3, method=1)
    # 0.8*5.199 = 4.1592
    check(result, [4.1592])


def test_py_series_is_applied_elementwise():
    tmean = series([20.0, 20.0])
    py = series([0.2, 0.3])
    result = blaney_criddle(tmean, LAT, py=py, method=1)
    # 0.65*0.2*17.33 = 2.2529; 0.65*0.3*17.33 = 3.37935
    check(result, [2.2529, 3.37935])


def test_method2_moderate_conditions():
    result = blaney_criddle(
        series([20.0]), LAT, wind=2.0, rhmin=40.0, n=8.0, nn=12.0,
        py=0.3, method=2,
    )
    # f = 0.3*17.33 = 5.199; n/N = 2/3
    # k1 = 0.172 - 0.666666667 - 1.41 = -1.904666667
    # b = 0.81917 - 0.163688 + 0.713666667 + 0.131298
    #     - 0.159157333 - 0.047736 = 1.293553333
    # PET = k1 + b*f = 4.820517113
    check(result, [4.820517113])


def test_method2_dry_windy_series_inputs():
    result = blaney_criddle(
        series([30.0]), LAT, wind=series([4.0]), rhmin=series([20.0]),
        n=series([10.0]), nn=series([12.5]), py=series([0.28]), method=2,
    )
    # f = 0.28*21.93 = 6.1404; n/N = 0.8
    # k1 = 0.086 - 0.8 - 1.41 = -2.124
    # b = 0.81917 - 0.081844 + 0.8564 + 0.262596
    #     - 0.0954944 - 0.047736 = 1.7130916
    # PET = -2.124 + 1.7130916*6.1404 = 8.39506766
    check(result, [8.39506766])


@pytest.mark.parametrize(
    "method, unclipped",
    [
        # f = 0.3*(0.46*-20+8.13) = -0.321
        (0, -1.85816),  # -1.55 + 0.96*-0.321
        (1, -0.20865),  # 0.65*-0.321
    ],
)
def test_clip_zero_methods_0_and_1(method, unclipped):
    tmean = series([-20.0])
    raw = blaney_criddle(tmean, LAT, py=0.3, method=method, clip_zero=False)
    clipped = blaney_criddle(tmean, LAT, py=0.3, method=method)
    check(raw, [unclipped])
    check(clipped, [0.0])


def test_clip_zero_method2():
    kwargs = dict(wind=0.0, rhmin=100.0, n=12.0, nn=12.0, py=0.2, method=2)
    tmean = series([0.0])
    # f = 0.2*8.13 = 1.626; n/N = 1; k1 = 0.43 - 1 - 1.41 = -1.98
    # b = 0.81917 - 0.40922 + 1.0705 - 0.59684 = 0.88361
    # PET = -1.98 + 0.88361*1.626 = -0.54325014
    check(blaney_criddle(tmean, LAT, clip_zero=False, **kwargs), [-0.54325014])
    check(blaney_criddle(tmean, LAT, **kwargs), [0.0])


def test_computed_py_at_equator_full_year():
    tmean = series([20.0] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, 0.0, method=1)
    # every day has 12 h, so py = 100*12/(365*12) = 100/365
    # PET = 0.65*(100/365)*17.33
    check(result, np.full(365, 0.65 * 100 / 365 * 17.33))


def test_computed_py_uses_entire_year_for_short_series():
    result = blaney_criddle(series([20.0] * 3), 0.0, method=1)
    # py is relative to the whole year, not the supplied days: 100/365
    check(result, np.full(3, 0.65 * 100 / 365 * 17.33))


def test_computed_py_sums_to_100_percent_over_year():
    tmean = series([20.0] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, LAT, k=1.0, method=1)
    py = np.asarray(result, dtype=float) / 17.33  # 0.46*20+8.13
    assert py.sum() == pytest.approx(100.0, rel=1e-6)


def test_computed_py_seasonality_northern_hemisphere():
    tmean = series([20.0] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, LAT, method=1)
    assert result.loc["2001-06-21"] > result.loc["2001-03-21"]
    assert result.loc["2001-03-21"] > result.loc["2001-12-21"]


# LOOKS WRONG: method 2 is attributed to McMahon et al. (2013) but has no elevation term, whereas I recall their FAO-24 procedure also applying a factor (1 + 0.1*elevation/1000), so high-altitude sites may be underestimated.
# LOOKS WRONG: lat is documented as "optional", but the signature makes it a required positional argument.

# NOT SETTLED: nn is optional and method 2 needs n/N; should an omitted nn be computed from lat and date, and with which daylight-hour formula?
# NOT SETTLED: for computed py in a leap year, is the annual daylight total taken over the 366-day calendar year or a standard 365-day year?
