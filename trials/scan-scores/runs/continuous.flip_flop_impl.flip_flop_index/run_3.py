import numpy as np
import pytest
import xarray as xr

from scores.continuous.flip_flop_impl import flip_flop_index


def _series(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["lead_day"],
        coords={"lead_day": np.arange(1, len(values) + 1)},
    )


@pytest.mark.parametrize(
    "values, expected",
    [
        # diffs 30+20+40=90; range 80-20=60; (90-60)/2=15
        ([50, 20, 40, 80], 15.0),
        # diffs 30+20=50; range 50-20=30; (50-30)/1=20
        ([50, 20, 40], 20.0),
        # diffs 4+3+6+5=18; range 8-1=7; (18-7)/3=11/3
        ([1, 5, 2, 8, 3], 11.0 / 3.0),
        # diffs 10+10+10=30; range 10; (30-10)/2=10
        ([0, 10, 0, 10], 10.0),
        # diffs 10+10=20; range 10; (20-10)/1=10
        ([-5, 5, -5], 10.0),
        # diffs 0.5+0.25=0.75; range 0.5; (0.75-0.5)/1=0.25
        ([1.0, 1.5, 1.25], 0.25),
        # increasing: diffs 1+2+4=7; range 7; 0/2=0
        ([1, 2, 4, 8], 0.0),
        # decreasing: diffs 3+4=7; range 7; 0/1=0
        ([9, 6, 2], 0.0),
        # constant: diffs 0; range 0; 0/2=0
        ([7, 7, 7, 7], 0.0),
    ],
)
def test_index_matches_equation(values, expected):
    result = flip_flop_index(_series(values), "lead_day")
    assert isinstance(result, xr.DataArray)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


@pytest.mark.parametrize(
    "transform, factor",
    [
        (lambda x: x + 1000.0, 1.0),  # offset cancels in differences: 15
        (lambda x: -x, 1.0),  # absolute differences and range unchanged: 15
        (lambda x: 3.0 * x, 3.0),  # every term scales by 3: 45
    ],
)
def test_index_offset_sign_and_scale(transform, factor):
    data = _series([50, 20, 40, 80])
    result = flip_flop_index(transform(data), "lead_day")
    # base value (90-60)/2=15, multiplied by factor
    np.testing.assert_allclose(result.values, 15.0 * factor)


@pytest.mark.parametrize("order", [("station", "lead_day"), ("lead_day", "station")])
def test_multidimensional_collapses_only_sampling_dim(order):
    data = xr.DataArray(
        [[50, 20, 40, 80], [1, 2, 3, 4], [0, 10, 0, 10]],
        dims=["station", "lead_day"],
        coords={"station": ["a", "b", "c"], "lead_day": [1, 2, 3, 4]},
    ).transpose(*order)
    result = flip_flop_index(data, "lead_day")
    assert result.dims == ("station",)
    # a: (90-60)/2=15; b: (3-3)/2=0; c: (30-10)/2=10
    np.testing.assert_allclose(result.sel(station=["a", "b", "c"]).values, [15.0, 0.0, 10.0])


def test_input_is_not_modified():
    data = _series([50, 20, 40, 80])
    original = data.copy(deep=True)
    flip_flop_index(data, "lead_day")
    xr.testing.assert_identical(data, original)


def test_result_records_sampling_dim():
    result = flip_flop_index(_series([50, 20, 40, 80]), "lead_day")
    assert result.attrs["sampling_dim"] == "lead_day"


def test_selections_return_dataset():
    result = flip_flop_index(
        _series([50, 20, 40, 80]), "lead_day", days123=[1, 2, 3], all_days=[1, 2, 3, 4]
    )
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == {"days123", "all_days"}
    # [50,20,40]: (50-30)/1=20
    np.testing.assert_allclose(result["days123"].values, 20.0)
    # [50,20,40,80]: (90-60)/2=15
    np.testing.assert_allclose(result["all_days"].values, 15.0)
    assert result.attrs["sampling_dim"] == "lead_day"
    assert result.attrs["selections"] == {"days123": [1, 2, 3], "all_days": [1, 2, 3, 4]}


def test_selections_use_coordinate_labels():
    data = xr.DataArray([50, 20, 40, 80], dims=["lead_day"], coords={"lead_day": [10, 20, 30, 40]})
    result = flip_flop_index(data, "lead_day", late=[20, 30, 40], gappy=[10, 20, 40])
    # [20,40,80]: (60-60)/1=0
    np.testing.assert_allclose(result["late"].values, 0.0)
    # [50,20,80]: diffs 30+60=90; range 60; (90-60)/1=30
    np.testing.assert_allclose(result["gappy"].values, 30.0)


def test_selections_multidimensional():
    data = xr.DataArray(
        [[50, 20, 40, 80], [0, 10, 0, 10]],
        dims=["station", "lead_day"],
        coords={"station": ["a", "b"], "lead_day": [1, 2, 3, 4]},
    )
    result = flip_flop_index(data, "lead_day", first=[1, 2, 3], last=[2, 3, 4])
    # first: a=[50,20,40] -> (50-30)/1=20; b=[0,10,0] -> (20-10)/1=10
    np.testing.assert_allclose(result["first"].sel(station=["a", "b"]).values, [20.0, 10.0])
    # last: a=[20,40,80] -> (60-60)/1=0; b=[10,0,10] -> (20-10)/1=10
    np.testing.assert_allclose(result["last"].sel(station=["a", "b"]).values, [0.0, 10.0])


@pytest.mark.parametrize(
    "values, expected",
    [
        # circular diffs 20+20+20=60; arc 350..10=20; (60-20)/2=20
        ([350, 10, 350, 10], 20.0),
        # steady turn through north: diffs 10+10=20; arc 20; 0/1=0
        ([350, 0, 10], 0.0),
        # circular diffs 20+30=50; arc 350..20=30; (50-30)/1=20
        ([10, 350, 20], 20.0),
        # diffs 90+90+90=270; arc 90; (270-90)/2=90
        ([0, 90, 0, 90], 90.0),
    ],
)
def test_angular_index_within_half_circle(values, expected):
    result = flip_flop_index(_series(values), "lead_day", is_angular=True)
    np.testing.assert_allclose(result.values, expected, atol=1e-10)


def test_angular_with_selections():
    result = flip_flop_index(_series([350, 10, 350, 10]), "lead_day", is_angular=True, days123=[1, 2, 3])
    # [350,10,350]: diffs 20+20=40; arc 20; (40-20)/1=20
    np.testing.assert_allclose(result["days123"].values, 20.0, atol=1e-10)


# NOT SETTLED: the angular "range" when directions span more than a half circle (e.g. 0, 130, 250) is not defined; should it be the smallest arc containing all directions, the largest pairwise angular separation, or something else?
# NOT SETTLED: the handling of a missing value within a series is not stated; should NaN make that index NaN, or be skipped with N reduced to the valid points?
