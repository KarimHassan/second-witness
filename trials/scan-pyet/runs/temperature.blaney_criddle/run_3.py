import numpy as np
import pandas as pd
import pytest

from pyet.temperature import blaney_criddle

LAT = 0.8727  # about 50 degrees north, in radians


def series(values, start="2001-06-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected, rel=1e-6):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected, rtol=rel)


def daylight_hours(index, lat):
    # FAO-56: decl = 0.409 sin(2 pi J / 365 - 1.39),
    # ws = arccos(-tan(lat) tan(decl)), N = 24 ws / pi
    j = index.dayofyear.to_numpy()
    decl = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    return 24 / np.pi * np.arccos(-np.tan(lat) * np.tan(decl))


def test_method_0_default_coefficients():
    result = blaney_criddle(series([0, 20, 30]), LAT, py=0.3)
    expected = [
        0.79144,  # -1.55 + 0.96*0.3*(0.46*0 + 8.13) = -1.55 + 0.96*2.439
        3.44104,  # -1.55 + 0.96*0.3*(0.46*20 + 8.13) = -1.55 + 0.96*5.199
        4.76584,  # -1.55 + 0.96*0.3*(0.46*30 + 8.13) = -1.55 + 0.96*6.579
    ]
    check(result, expected)


def test_method_0_custom_coefficients():
    result = blaney_criddle(series([20]), LAT, a=-2.0, b=1.0, py=0.3)
    check(result, [3.199])  # -2 + 1*5.199


def test_method_1_default_k():
    result = blaney_criddle(series([0, 20, 30]), LAT, py=0.3, method=1)
    expected = [
        1.58535,  # 0.65*2.439
        3.37935,  # 0.65*5.199
        4.27635,  # 0.65*6.579
    ]
    check(result, expected)


def test_method_1_custom_k():
    result = blaney_criddle(series([20]), LAT, k=0.85, py=0.3, method=1)
    check(result, [4.41915])  # 0.85*5.199


def test_py_as_series():
    result = blaney_criddle(
        series([20, 20]), LAT, py=series([0.25, 0.3]), method=1
    )
    # 0.65*0.25*17.33 = 2.816125; 0.65*0.3*17.33 = 3.37935
    check(result, [2.816125, 3.37935])


def test_method_2_scalar_auxiliary_inputs():
    result = blaney_criddle(
        series([20]), LAT, wind=2.0, rhmin=40.0, n=8.0, nn=12.0, py=0.3, method=2
    )
    # f = 0.3*17.33 = 5.199; n/N = 2/3
    # k1 = 0.0043*40 - 2/3 - 1.41 = -1.9046667
    # bvar = 0.81917 - 0.163688 + 0.7136667 + 0.131298 - 0.1591573 - 0.047736
    #      = 1.2935533
    # PET = -1.9046667 + 1.2935533*5.199 = 4.820517
    check(result, [4.820517])


def test_method_2_series_auxiliary_inputs():
    result = blaney_criddle(
        series([20, 25]),
        LAT,
        wind=series([2, 4]),
        rhmin=series([40, 70]),
        n=series([8, 5]),
        nn=series([12, 10]),
        py=series([0.3, 0.28]),
        method=2,
    )
    # day 1: 4.820517 (arithmetic as in the scalar test)
    # day 2: f = 0.28*19.63 = 5.4964; k1 = 0.301 - 0.5 - 1.41 = -1.609
    # bvar = 0.81917 - 0.286454 + 0.53525 + 0.262596 - 0.208894 - 0.167076
    #      = 0.954592
    # PET = -1.609 + 0.954592*5.4964 = 3.637819
    check(result, [4.820517, 3.637819])


@pytest.mark.parametrize(
    "method, unclipped",
    [
        (0, -1.85816),  # -1.55 + 0.96*0.3*(0.46*-20 + 8.13) = -1.55 + 0.96*-0.321
        (1, -0.20865),  # 0.65*-0.321
    ],
)
def test_negative_values_clipped_only_when_requested(method, unclipped):
    tmean = series([-20])
    clipped = blaney_criddle(tmean, LAT, py=0.3, method=method)
    raw = blaney_criddle(tmean, LAT, py=0.3, method=method, clip_zero=False)
    check(clipped, [0.0])
    check(raw, [unclipped])


def test_series_index_is_preserved():
    tmean = series([10, 15, 20])
    result = blaney_criddle(tmean, LAT, py=0.3)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_computed_py_at_equator_uses_entire_year():
    result = blaney_criddle(series([20, 20, 20]), 0.0, method=1)
    # every day has 12 h, so py = 100*12/(365*12) = 100/365
    # PET = 0.65*(100/365)*17.33 = 3.0861644
    check(result, [3.0861644] * 3)


def test_computed_py_sums_to_100_percent_over_a_year():
    tmean = series([20] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, LAT, method=1)
    # sum(PET) = 0.65*17.33*sum(py) = 0.65*17.33*100 = 1126.45
    assert np.asarray(result).sum() == pytest.approx(1126.45, rel=1e-6)


def test_computed_py_follows_daylight_hours_at_midlatitude():
    tmean = series([20] * 365, start="2001-01-01")
    result = blaney_criddle(tmean, LAT, method=1)
    hours = daylight_hours(tmean.index, LAT)
    py = 100 * hours / hours.sum()  # daily share of annual daylight, in percent
    check(result, 0.65 * py * 17.33, rel=1e-2)  # 0.46*20 + 8.13 = 17.33


# LOOKS WRONG: lat is documented as "optional", I would expect it to be described as required, because the signature gives it no default.

# NOT SETTLED: wind is called "mean day wind speed" while the equation uses u_2; should method 2 receive the daytime or the 24-hour mean wind speed at 2 m?
