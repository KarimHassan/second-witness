import numpy as np
import pytest
import xarray as xr

from scores.categorical.multicategorical_impl import seeps

# Representative amounts for a light/heavy threshold of 10 mm
DRY, LIGHT, HEAVY = 0.0, 5.0, 20.0


def _da(values, dim="x"):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(values, dims=[dim], coords={dim: np.arange(values.size)})


def _pointwise(fcst, obs, p1, threshold=10.0, **kwargs):
    n = len(fcst)
    return seeps(
        _da(fcst),
        _da(obs),
        _da(np.broadcast_to(p1, n)),
        _da(np.broadcast_to(threshold, n)),
        preserve_dims="all",
        **kwargs,
    )


def test_full_penalty_matrix():
    # p1 = 0.4, p3 = (1 - 0.4) / 3 = 0.2
    fcst = [DRY, DRY, DRY, LIGHT, LIGHT, LIGHT, HEAVY, HEAVY, HEAVY]
    obs = [DRY, LIGHT, HEAVY] * 3
    expected = [
        0.0,
        5 / 6,  # 0.5 * 1/0.6
        10 / 3,  # 0.5 * (1/0.2 + 1/0.6)
        1.25,  # 0.5 * 1/0.4
        0.0,
        2.5,  # 0.5 * 1/0.2
        1.875,  # 0.5 * (1/0.4 + 1/0.8)
        0.625,  # 0.5 * 1/0.8
        0.0,
    ]
    np.testing.assert_allclose(_pointwise(fcst, obs, 0.4).values, expected)


@pytest.mark.parametrize("p1", [0.2, 0.4, 0.7])
@pytest.mark.parametrize("constant_fcst", [DRY, LIGHT, HEAVY])
def test_constant_forecast_has_expected_score_of_one(p1, constant_fcst):
    # Equitability: weighting each observed category by its climatological
    # probability (p1, 2*p3, p3) gives an expected score of 1
    p3 = (1 - p1) / 3
    result = seeps(
        _da([constant_fcst] * 3),
        _da([DRY, LIGHT, HEAVY]),
        _da([p1] * 3),
        _da([10.0] * 3),
        weights=_da([p1, 2 * p3, p3]),
    )
    np.testing.assert_allclose(result.values, 1.0)


def test_dry_threshold_is_inclusive():
    # 0.2 is dry, so (dry, dry) = 0; 0.21 is light: 0.5 * 1/0.4 = 1.25
    result = _pointwise([0.2, 0.21], [0.0, 0.0], 0.4)
    np.testing.assert_allclose(result.values, [0.0, 1.25])


def test_light_heavy_threshold_is_in_light_category():
    # 10 is light, so (light, light) = 0; 10.01 is heavy: 0.5 * 1/0.8 = 0.625
    result = _pointwise([10.0, 10.01], [5.0, 5.0], 0.4)
    np.testing.assert_allclose(result.values, [0.0, 0.625])


def test_custom_dry_light_threshold():
    # With a threshold of 1.0, 0.5 is dry: (dry, dry) = 0
    # With the default 0.2 it would be light: 0.5 * 1/0.4 = 1.25
    custom = _pointwise([0.5], [0.0], 0.4, dry_light_threshold=1.0)
    default = _pointwise([0.5], [0.0], 0.4)
    np.testing.assert_allclose(custom.values, [0.0])
    np.testing.assert_allclose(default.values, [1.25])


def test_light_heavy_threshold_varies_by_point():
    # Amount 8 is light where threshold is 10 (score 0)
    # and heavy where threshold is 6: (heavy, dry) = 1.875
    result = _pointwise([8.0, 8.0], [5.0, 0.0], 0.4, threshold=[10.0, 6.0])
    np.testing.assert_allclose(result.values, [0.0, 1.875])


def test_default_masking_includes_bounds():
    # (dry, light) = 0.5 / (1 - p1)
    p1 = [0.05, 0.1, 0.85, 0.9]
    result = _pointwise([DRY] * 4, [LIGHT] * 4, p1)
    expected = [np.nan, 0.5 / 0.9, 0.5 / 0.15, np.nan]
    np.testing.assert_allclose(result.values, expected)


def test_masking_disabled():
    # (dry, light) = 0.5 / (1 - p1)
    result = _pointwise([DRY] * 2, [LIGHT] * 2, [0.05, 0.9], mask_clim_extremes=False)
    np.testing.assert_allclose(result.values, [0.5 / 0.95, 0.5 / 0.1])


def test_custom_mask_limits():
    # (dry, light) = 0.5 / (1 - p1); only p1 = 0.5 lies within [0.3, 0.6]
    result = _pointwise(
        [DRY] * 3,
        [LIGHT] * 3,
        [0.2, 0.5, 0.7],
        lower_masked_value=0.3,
        upper_masked_value=0.6,
    )
    np.testing.assert_allclose(result.values, [np.nan, 1.0, np.nan])


def test_masked_points_excluded_from_mean():
    # Scores: 0.5/0.6 = 5/6, 0, masked. Mean = (5/6 + 0) / 2 = 5/12
    result = seeps(
        _da([DRY, DRY, DRY]),
        _da([LIGHT, DRY, HEAVY]),
        _da([0.4, 0.4, 0.95]),
        _da([10.0] * 3),
    )
    np.testing.assert_allclose(result.values, 5 / 12)


def test_weighted_mean():
    # Scores 1.25 and 2.5; (1*1.25 + 3*2.5) / 4 = 2.1875
    result = seeps(
        _da([LIGHT, LIGHT]),
        _da([DRY, HEAVY]),
        _da([0.4, 0.4]),
        _da([10.0, 10.0]),
        weights=_da([1.0, 3.0]),
    )
    np.testing.assert_allclose(result.values, 2.1875)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["station"]}, {"reduce_dims": ["time"]}])
def test_dimension_reduction(kwargs):
    coords = {"time": [0, 1], "station": [0, 1]}
    fcst = xr.DataArray([[DRY, LIGHT], [HEAVY, LIGHT]], dims=["time", "station"], coords=coords)
    obs = xr.DataArray([[LIGHT, HEAVY], [DRY, LIGHT]], dims=["time", "station"], coords=coords)
    p1 = xr.DataArray([0.4, 0.4], dims=["station"], coords={"station": [0, 1]})
    threshold = xr.DataArray([10.0, 10.0], dims=["station"], coords={"station": [0, 1]})
    result = seeps(fcst, obs, p1, threshold, **kwargs)
    # station 0: (5/6 + 1.875) / 2; station 1: (2.5 + 0) / 2
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.values, [(5 / 6 + 1.875) / 2, 1.25])


@pytest.mark.parametrize("bad_p1", [-0.1, 1.1])
def test_prob_dry_out_of_range_raises(bad_p1):
    with pytest.raises(ValueError):
        seeps(_da([DRY]), _da([DRY]), _da([bad_p1]), _da([10.0]))


@pytest.mark.parametrize("edge_p1", [0.0, 1.0])
def test_prob_dry_of_zero_or_one_warns(edge_p1):
    with pytest.warns(Warning):
        seeps(_da([DRY]), _da([DRY]), _da([edge_p1]), _da([10.0]))


# LOOKS WRONG: `obs` is described as "(e.g., precipitation forecasts in mm)", I would expect "precipitation observations in mm", because this argument holds the observed values.

# NOT SETTLED: missing climatology (NaN light_heavy_threshold) where fcst and obs are both dry, should the score be 0 (the threshold is not needed) or NaN (the point is excluded)?
