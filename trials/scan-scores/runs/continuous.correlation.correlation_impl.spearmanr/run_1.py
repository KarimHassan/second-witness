import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import spearmanr


def _da(values, dims=("x",), coords=None):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims), coords=coords)


def _grid_pair():
    coords = {"time": [10, 20], "station": ["a", "b", "c"]}
    fcst = _da([[1, 2, 3], [4, 5, 6]], ("time", "station"), coords)
    obs = _da([[2, 1, 3], [6, 4, 5]], ("time", "station"), coords)
    return fcst, obs


def test_documented_example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = _da([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], ("time", "location"), coords)
    obs = _da([[-3.4, 13.4, 0.1], [0.4, 10.2, 4.5]], ("time", "location"), coords)

    result = spearmanr(fcst, obs, reduce_dims="location")

    # time 1: R(f)=[2,3,1], R(o)=[1,3,2], sum d^2=2, 1 - 6*2/(3*8) = 0.5
    # time 2: R(f)=[1,3,2], R(o)=[1,3,2], sum d^2=0, result 1
    assert result.dims == ("time",)
    np.testing.assert_array_equal(result["time"].values, [1, 2])
    np.testing.assert_allclose(result.values, [0.5, 1.0])


def test_rank_correlation_differs_from_value_correlation():
    fcst = _da([1, 2, 3, 4, 5])
    obs = _da([1, 3, 2, 5, 1000])

    result = spearmanr(fcst, obs)

    # R(f)=[1,2,3,4,5], R(o)=[1,3,2,4,5], d=[0,-1,1,0,0]
    # 1 - 6*2/(5*24) = 0.9
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.9)


@pytest.mark.parametrize(
    "obs_values, expected",
    [
        ([1, 8, 27, 64, 125], 1.0),  # same ranks as fcst, so rho = 1
        ([50, 40, 8, 7, -100], -1.0),  # reversed ranks, so rho = -1
    ],
)
def test_monotonic_relationships(obs_values, expected):
    result = spearmanr(_da([1, 2, 3, 4, 5]), _da(obs_values))

    np.testing.assert_allclose(result.values, expected)


def test_ties_use_average_ranks():
    fcst = _da([1, 2, 2, 3])
    obs = _da([1, 2, 3, 4])

    result = spearmanr(fcst, obs)

    # R(f)=[1,2.5,2.5,4], R(o)=[1,2,3,4], both have mean 2.5
    # deviations: [-1.5,0,0,1.5] and [-1.5,-0.5,0.5,1.5]
    # sum of products=4.5, sums of squares=4.5 and 5
    # rho = 4.5 / sqrt(4.5*5) = sqrt(0.9)
    np.testing.assert_allclose(result.values, np.sqrt(0.9))


@pytest.mark.parametrize(
    "fcst_values, obs_values",
    [
        ([1, 2, 3, 4, 5], [2, np.nan, 1, 4, 3]),
        ([1, np.nan, 3, 4, 5], [2, -10, 1, 4, 3]),
    ],
)
def test_nans_are_matched_before_ranking(fcst_values, obs_values):
    result = spearmanr(_da(fcst_values), _da(obs_values))

    # Remaining pairs: (1,2), (3,1), (4,4), (5,3)
    # R(f)=[1,2,3,4], R(o)=[2,1,4,3], sum d^2=4
    # 1 - 6*4/(4*15) = 0.6
    np.testing.assert_allclose(result.values, 0.6)


def test_default_reduces_all_dimensions_jointly():
    fcst, obs = _grid_pair()

    result = spearmanr(fcst, obs)

    # R(f)=[1..6], R(o)=[2,1,3,6,4,5], sum d^2=1+1+0+4+1+1=8
    # 1 - 6*8/(6*35) = 27/35
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 27 / 35)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "station"}, {"preserve_dims": "time"}])
def test_reduce_station_preserve_time(kwargs):
    fcst, obs = _grid_pair()

    result = spearmanr(fcst, obs, **kwargs)

    # time 10: R(o)=[2,1,3], sum d^2=2, 1 - 12/24 = 0.5
    # time 20: R(o)=[3,1,2], sum d^2=6, 1 - 36/24 = -0.5
    assert result.dims == ("time",)
    np.testing.assert_array_equal(result["time"].values, [10, 20])
    np.testing.assert_allclose(result.values, [0.5, -0.5])


def test_reduce_time_preserves_station():
    fcst, obs = _grid_pair()

    result = spearmanr(fcst, obs, reduce_dims=["time"])

    # Each station has f and o both increasing over time, so rho = 1
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.values, [1.0, 1.0, 1.0])


def test_dataset_variables_are_scored_separately():
    fcst = xr.Dataset({"u": _da([1, 2, 3]), "v": _da([1, 2, 3])})
    obs = xr.Dataset({"u": _da([2, 1, 3]), "v": _da([3, 2, 1])})

    result = spearmanr(fcst, obs)

    assert isinstance(result, xr.Dataset)
    # u: sum d^2=2, 1 - 12/24 = 0.5
    np.testing.assert_allclose(result["u"].values, 0.5)
    # v: reversed ranks, sum d^2=8, 1 - 48/24 = -1
    np.testing.assert_allclose(result["v"].values, -1.0)


def test_inputs_are_not_modified():
    fcst = _da([3, np.nan, 1, 2])
    obs = _da([1, 2, np.nan, 4])
    fcst_before = fcst.copy(deep=True)
    obs_before = obs.copy(deep=True)

    spearmanr(fcst, obs)

    xr.testing.assert_identical(fcst, fcst_before)
    xr.testing.assert_identical(obs, obs_before)


def test_non_xarray_input_raises_type_error():
    with pytest.raises(TypeError):
        spearmanr(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]))


def test_mismatched_dataset_variables_raise_value_error():
    fcst = xr.Dataset({"u": _da([1, 2, 3])})
    obs = xr.Dataset({"v": _da([1, 2, 3])})

    with pytest.raises(ValueError):
        spearmanr(fcst, obs)


# LOOKS WRONG: `preserve_dims` says 'all' allows all dimensions to be preserved, but Raises says preserving all dimensions raises ValueError; I would expect the 'all' sentence to be removed, since a correlation needs at least one reduced dimension.
