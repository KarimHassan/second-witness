import numpy as np
import pytest
import xarray as xr

from scores.continuous.flip_flop_impl import flip_flop_index


def _series(values, labels=None):
    if labels is None:
        labels = list(range(1, len(values) + 1))
    return xr.DataArray(values, dims=["lead_day"], coords={"lead_day": labels})


def test_documented_example():
    result = flip_flop_index(_series([50, 20, 40, 80]), "lead_day")
    # steps 30+20+40=90; range 80-20=60; (90-60)/(4-2)=15
    np.testing.assert_allclose(result.values, 15.0)
    assert result.dims == ()


def test_three_points():
    result = flip_flop_index(_series([1.0, 5.0, 2.0]), "lead_day")
    # steps 4+3=7; range 5-1=4; (7-4)/1=3
    np.testing.assert_allclose(result.values, 3.0)


def test_alternating_series():
    result = flip_flop_index(_series([0, 10, 0, 10, 0]), "lead_day")
    # steps 10*4=40; range 10; (40-10)/3=10
    np.testing.assert_allclose(result.values, 10.0)


@pytest.mark.parametrize(
    "values",
    [[1, 2, 4, 8, 16], [16, 8, 4, 2, 1], [7, 7, 7, 7], [1, 1, 3, 3]],
)
def test_monotonic_series_is_zero(values):
    result = flip_flop_index(_series(values), "lead_day")
    # monotonic: sum of steps equals range, so numerator is 0
    np.testing.assert_allclose(result.values, 0.0)


def test_negative_and_fractional_values():
    result = flip_flop_index(_series([-2.5, 1.5, -4.0, 0.0]), "lead_day")
    # steps 4+5.5+4=13.5; range 1.5-(-4)=5.5; (13.5-5.5)/2=4
    np.testing.assert_allclose(result.values, 4.0)


def test_multidimensional_collapses_only_sampling_dim():
    data = xr.DataArray(
        [[50, 20, 40, 80], [1, 2, 3, 4], [0, 10, 0, 10]],
        dims=["station", "lead_day"],
        coords={"station": [101, 102, 103], "lead_day": [1, 2, 3, 4]},
    )
    result = flip_flop_index(data, "lead_day")
    # row 1: (90-60)/2=15; row 2: (3-3)/2=0; row 3: (30-10)/2=10
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.sel(station=[101, 102, 103]).values, [15.0, 0.0, 10.0])


def test_sampling_dim_first():
    data = xr.DataArray(
        [[50, 1], [20, 5], [40, 2]],
        dims=["lead_day", "station"],
        coords={"lead_day": [1, 2, 3], "station": [101, 102]},
    )
    result = flip_flop_index(data, "lead_day")
    # station 101: (30+20)-30=20; station 102: (4+3)-4=3; N-2=1
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.sel(station=[101, 102]).values, [20.0, 3.0])


def test_selections_return_dataset():
    result = flip_flop_index(
        _series([50, 20, 40, 80]), "lead_day", days123=[1, 2, 3], all_days=[1, 2, 3, 4]
    )
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == {"days123", "all_days"}
    # days123: (30+20-30)/1=20
    np.testing.assert_allclose(result["days123"].values, 20.0)
    # all_days: (90-60)/2=15
    np.testing.assert_allclose(result["all_days"].values, 15.0)


def test_selections_use_coordinate_labels():
    data = _series([100, 50, 20, 40, 80], labels=[10, 20, 30, 40, 50])
    result = flip_flop_index(data, "lead_day", later=[20, 30, 40, 50])
    # values 50,20,40,80: (90-60)/2=15
    np.testing.assert_allclose(result["later"].values, 15.0)


def test_angular_away_from_wraparound():
    result = flip_flop_index(_series([10, 50, 20, 60]), "lead_day", is_angular=True)
    # steps 40+30+40=110; arc from 10 to 60 is 50; (110-50)/2=30
    np.testing.assert_allclose(result.values, 30.0)


def test_angular_across_north():
    result = flip_flop_index(_series([350, 10, 350, 10]), "lead_day", is_angular=True)
    # shortest steps 20*3=60; smallest arc 350 to 10 is 20; (60-20)/2=20
    np.testing.assert_allclose(result.values, 20.0)


def test_angular_steady_turn_across_north_is_zero():
    result = flip_flop_index(_series([340, 350, 5, 20]), "lead_day", is_angular=True)
    # shortest steps 10+15+15=40; smallest arc 340 to 20 is 40; (40-40)/2=0
    np.testing.assert_allclose(result.values, 0.0)


# NOT SETTLED: the equation's max minus min is linear and no angular range is defined; for directions spread over more than 180 degrees, should the range be the smallest arc containing all points, or the arc swept by the successive turns?
# NOT SETTLED: handling of missing values (NaN) in a series is unstated; should the index be NaN, or be computed from the remaining points with N reduced?
