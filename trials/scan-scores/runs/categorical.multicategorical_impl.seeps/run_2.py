import numpy as np
import pytest
import xarray as xr

from scores.categorical.multicategorical_impl import seeps

# Test values: dry = 0 mm, light = 5 mm, heavy = 20 mm, light/heavy threshold = 10 mm.
DRY, LIGHT, HEAVY = 0.0, 5.0, 20.0


def _da(values, dim="x"):
    return xr.DataArray(np.array(values, dtype=float), dims=[dim], coords={dim: np.arange(len(values))})


def _pointwise(fcst, obs, p1, threshold=10.0, **kwargs):
    return seeps(
        _da(fcst),
        _da(obs),
        xr.DataArray(p1),
        xr.DataArray(threshold),
        preserve_dims="all",
        **kwargs,
    )


ALL_FCST = [DRY, DRY, DRY, LIGHT, LIGHT, LIGHT, HEAVY, HEAVY, HEAVY]
ALL_OBS = [DRY, LIGHT, HEAVY, DRY, LIGHT, HEAVY, DRY, LIGHT, HEAVY]


def test_full_penalty_matrix_p1_0_4():
    # p1 = 0.4, p3 = (1 - 0.4) / 3 = 0.2
    expected = [
        0.0,  # dry/dry
        5 / 6,  # 0.5 * 1/0.6
        10 / 3,  # 0.5 * (1/0.2 + 1/0.6)
        1.25,  # 0.5 * 1/0.4
        0.0,  # light/light
        2.5,  # 0.5 * 1/0.2
        1.875,  # 0.5 * (1/0.4 + 1/0.8)
        0.625,  # 0.5 * 1/0.8
        0.0,  # heavy/heavy
    ]
    result = _pointwise(ALL_FCST, ALL_OBS, 0.4)
    np.testing.assert_allclose(result.values, expected)


def test_full_penalty_matrix_p1_0_7():
    # p1 = 0.7, p3 = (1 - 0.7) / 3 = 0.1
    expected = [
        0.0,
        5 / 3,  # 0.5 * 1/0.3
        20 / 3,  # 0.5 * (1/0.1 + 1/0.3)
        5 / 7,  # 0.5 * 1/0.7
        0.0,
        5.0,  # 0.5 * 1/0.1
        80 / 63,  # 0.5 * (1/0.7 + 1/0.9)
        5 / 9,  # 0.5 * 1/0.9
        0.0,
    ]
    result = _pointwise(ALL_FCST, ALL_OBS, 0.7)
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize("category", [DRY, LIGHT, HEAVY])
def test_constant_forecast_scores_one_under_climatology(category):
    # p1 = 0.4, so (p1, p2, p3) = (0.4, 0.4, 0.2), sampled as 2 dry, 2 light, 1 heavy.
    # dry fcst:   (2*0 + 2*5/6 + 10/3) / 5 = 1
    # light fcst: (2*1.25 + 0 + 2.5) / 5 = 1
    # heavy fcst: (2*1.875 + 2*0.625 + 0) / 5 = 1
    obs = _da([DRY, DRY, LIGHT, LIGHT, HEAVY])
    fcst = _da([category] * 5)
    result = seeps(fcst, obs, xr.DataArray(0.4), xr.DataArray(10.0))
    np.testing.assert_allclose(result.values, 1.0)


def test_dry_light_threshold_is_included_in_dry():
    # fcst 0.2 is dry, obs 0.2 is dry: 0
    # fcst 0.2 is dry, obs 0.21 is light: 0.5 * 1/0.6 = 5/6
    # fcst 0.21 is light, obs 0.2 is dry: 0.5 * 1/0.4 = 1.25
    result = _pointwise([0.2, 0.2, 0.21], [0.2, 0.21, 0.2], 0.4)
    np.testing.assert_allclose(result.values, [0.0, 5 / 6, 1.25])


def test_light_heavy_threshold_is_included_in_light():
    # fcst 10 is light, obs 10 is light: 0
    # fcst 10 is light, obs 10.01 is heavy: 0.5 * 1/0.2 = 2.5
    # fcst 10.01 is heavy, obs 10 is light: 0.5 * 1/0.8 = 0.625
    result = _pointwise([10.0, 10.0, 10.01], [10.0, 10.01, 10.0], 0.4)
    np.testing.assert_allclose(result.values, [0.0, 2.5, 0.625])


def test_custom_dry_light_threshold():
    # With a 1 mm threshold, 0.5 mm is dry: dry fcst, light obs = 5/6
    result = _pointwise([0.5], [LIGHT], 0.4, dry_light_threshold=1.0)
    np.testing.assert_allclose(result.values, [5 / 6])


@pytest.mark.parametrize(
    "p1, expected",
    [
        (0.1, 5.0),  # p3 = 0.3; light fcst, dry obs: 0.5 * 1/0.1
        (0.85, 0.5 / 0.85),  # light fcst, dry obs: 0.5 * 1/0.85
    ],
)
def test_mask_limits_are_included(p1, expected):
    result = _pointwise([LIGHT], [DRY], p1)
    np.testing.assert_allclose(result.values, [expected])


@pytest.mark.parametrize("p1", [0.09, 0.86])
def test_climatological_extremes_are_masked(p1):
    result = _pointwise([LIGHT], [DRY], p1)
    assert np.isnan(result.values).all()


@pytest.mark.parametrize(
    "p1, expected",
    [
        (0.05, 10.0),  # 0.5 * 1/0.05
        (0.9, 5 / 9),  # 0.5 * 1/0.9
    ],
)
def test_masking_can_be_disabled(p1, expected):
    result = _pointwise([LIGHT], [DRY], p1, mask_clim_extremes=False)
    np.testing.assert_allclose(result.values, [expected])


def test_custom_mask_limits():
    # p1 = 0.05 is inside [0.01, 0.95]: 0.5 * 1/0.05 = 10
    inside = _pointwise([LIGHT], [DRY], 0.05, lower_masked_value=0.01, upper_masked_value=0.95)
    np.testing.assert_allclose(inside.values, [10.0])
    # p1 = 0.4 is outside [0.5, 0.6]
    outside = _pointwise([LIGHT], [DRY], 0.4, lower_masked_value=0.5, upper_masked_value=0.6)
    assert np.isnan(outside.values).all()


def test_documented_example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], coords=coords, dims=["time", "location"])
    obs = xr.DataArray([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]], coords=coords, dims=["time", "location"])
    loc = {"location": ["A", "B", "C"]}
    p1 = xr.DataArray([0.5, 0.7, 0.9], coords=loc, dims=["location"])
    threshold = xr.DataArray([14.0, 18.0, 6.0], coords=loc, dims=["location"])
    # C is masked (0.9 > 0.85). The only error among A and B is dry fcst, light obs
    # at A: 0.5 * 1/0.5 = 1. Mean over 4 valid points = 1/4.
    result = seeps(fcst, obs, p1, threshold)
    np.testing.assert_allclose(result.values, 0.25)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": "station"}, {"reduce_dims": "time"}])
def test_station_dependent_climatology_and_dimension_reduction(kwargs):
    coords = {"time": [0, 1], "station": ["a", "b"]}
    fcst = xr.DataArray([[DRY, DRY], [LIGHT, LIGHT]], coords=coords, dims=["time", "station"])
    obs = xr.DataArray([[LIGHT, LIGHT], [DRY, HEAVY]], coords=coords, dims=["time", "station"])
    p1 = xr.DataArray([0.4, 0.7], coords={"station": ["a", "b"]}, dims=["station"])
    threshold = xr.DataArray([10.0, 30.0], coords={"station": ["a", "b"]}, dims=["station"])
    # a: (dry/light 5/6 + light/dry 1.25) / 2 = 25/24
    # b: 20 mm is light with a 30 mm threshold, so (dry/light 5/3 + light/light 0) / 2 = 5/6
    result = seeps(fcst, obs, p1, threshold, **kwargs)
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [25 / 24, 5 / 6])


def test_weighted_mean_ignores_masked_points():
    fcst = _da([DRY, DRY, DRY])
    obs = _da([LIGHT, HEAVY, HEAVY])
    p1 = _da([0.4, 0.4, 0.95])
    weights = _da([3.0, 1.0, 100.0])
    # Third point is masked. (3 * 5/6 + 1 * 10/3) / (3 + 1) = 35/24
    result = seeps(fcst, obs, p1, xr.DataArray(10.0), weights=weights)
    np.testing.assert_allclose(result.values, 35 / 24)


@pytest.mark.parametrize("fcst, obs", [(np.nan, DRY), (DRY, np.nan), (np.nan, np.nan)])
def test_missing_forecast_or_observation_gives_nan(fcst, obs):
    result = _pointwise([fcst], [obs], 0.4)
    assert np.isnan(result.values).all()


@pytest.mark.parametrize("p1", [-0.1, 1.1])
def test_prob_dry_outside_unit_interval_raises(p1):
    with pytest.raises(ValueError):
        _pointwise([DRY], [DRY], p1)


@pytest.mark.parametrize("p1", [0.0, 1.0])
def test_prob_dry_of_zero_or_one_warns(p1):
    with pytest.warns(Warning):
        _pointwise([DRY], [DRY], p1)


# LOOKS WRONG: `obs` is described as "An array of real-valued observations (e.g., precipitation forecasts in mm)", I would expect "precipitation observations in mm", because this argument holds observations, not forecasts.
# NOT SETTLED: a NaN in light_heavy_threshold with valid fcst, obs and prob_dry, so should the score be NaN everywhere there, or still be computed where the categories do not depend on that threshold (e.g. both dry)?
