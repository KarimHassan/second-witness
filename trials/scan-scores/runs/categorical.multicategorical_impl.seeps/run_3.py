import numpy as np
import pytest
import xarray as xr

from scores.categorical.multicategorical_impl import seeps

# Category representatives for light/heavy threshold 10 mm and dry threshold 0.2 mm
DRY, LIGHT, HEAVY = 0.0, 5.0, 20.0


def _arr(values, dim="x"):
    return xr.DataArray(np.array(values, dtype=float), dims=[dim], coords={dim: np.arange(len(values))})


def _all_pairs():
    """The nine (forecast, observation) category pairs, row-major by forecast."""
    fcst = _arr([DRY, DRY, DRY, LIGHT, LIGHT, LIGHT, HEAVY, HEAVY, HEAVY])
    obs = _arr([DRY, LIGHT, HEAVY, DRY, LIGHT, HEAVY, DRY, LIGHT, HEAVY])
    return fcst, obs


def _score(fcst, obs, p1, threshold=10.0, **kwargs):
    return seeps(_arr(fcst), _arr(obs), xr.DataArray(p1), xr.DataArray(threshold), **kwargs)


def test_full_penalty_matrix_p1_04():
    fcst, obs = _all_pairs()
    result = seeps(fcst, obs, xr.DataArray(0.4), xr.DataArray(10.0), preserve_dims="all")
    # p1=0.4, p3=(1-0.4)/3=0.2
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
    np.testing.assert_allclose(result.values, expected)


def test_full_penalty_matrix_p1_07():
    fcst, obs = _all_pairs()
    result = seeps(fcst, obs, xr.DataArray(0.7), xr.DataArray(10.0), preserve_dims="all")
    # p1=0.7, p3=(1-0.7)/3=0.1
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
    np.testing.assert_allclose(result.values, expected)


def test_default_reduces_all_dims_with_mean():
    fcst, obs = _all_pairs()
    result = seeps(fcst, obs, xr.DataArray(0.4), xr.DataArray(10.0))
    # (5/6 + 10/3 + 1.25 + 2.5 + 1.875 + 0.625) / 9 = (125/12) / 9 = 125/108
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 125 / 108)


@pytest.mark.parametrize("constant_forecast", [DRY, LIGHT, HEAVY])
def test_constant_forecast_has_expected_score_of_one(constant_forecast):
    # Equitability: p1=0.4, p2=0.4, p3=0.2
    # dry:   0.4*5/6 + 0.2*10/3 = 1
    # light: 0.4*1.25 + 0.2*2.5 = 1
    # heavy: 0.4*1.875 + 0.4*0.625 = 1
    result = _score(
        [constant_forecast] * 3,
        [DRY, LIGHT, HEAVY],
        0.4,
        weights=_arr([0.4, 0.4, 0.2]),
    )
    np.testing.assert_allclose(result.values, 1.0)


def test_thresholds_are_inclusive_of_lower_category():
    # 0.2 is dry, 10.0 is light: all four forecasts match their observations' categories
    result = _score([0.2, 10.0, 0.21, 10.01], [0.0, 5.0, 5.0, 20.0], 0.4, preserve_dims="all")
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0, 0.0])


def test_observation_on_thresholds():
    # fcst dry, obs 0.2 (dry): 0
    # fcst dry, obs 10.0 (light): 0.5 * 1/0.6 = 5/6
    result = _score([0.0, 0.0], [0.2, 10.0], 0.4, preserve_dims="all")
    np.testing.assert_allclose(result.values, [0.0, 5 / 6])


def test_custom_dry_light_threshold():
    # With dry threshold 1.0, fcst 0.8 is dry and obs 1.5 is light: 0.5 * 1/0.6 = 5/6
    result = _score([0.8], [1.5], 0.4, dry_light_threshold=1.0)
    np.testing.assert_allclose(result.values, 5 / 6)


def test_location_dependent_climatology_and_threshold():
    coords = {"time": [0, 1], "location": ["a", "b"]}
    fcst = xr.DataArray([[0.0, 0.0], [8.0, 8.0]], dims=["time", "location"], coords=coords)
    obs = xr.DataArray([[8.0, 8.0], [0.0, 0.0]], dims=["time", "location"], coords=coords)
    p1 = xr.DataArray([0.4, 0.7], dims=["location"], coords={"location": ["a", "b"]})
    threshold = xr.DataArray([5.0, 10.0], dims=["location"], coords={"location": ["a", "b"]})

    result = seeps(fcst, obs, p1, threshold, reduce_dims="time")

    # a: 8 mm is heavy. (dry, heavy) = 10/3; (heavy, dry) = 1.875; mean = 125/48
    # b: 8 mm is light. (dry, light) = 5/3; (light, dry) = 5/7; mean = 25/21
    np.testing.assert_allclose(result.sel(location="a").values, 125 / 48)
    np.testing.assert_allclose(result.sel(location="b").values, 25 / 21)


def test_preserve_dims_named():
    coords = {"time": [0, 1], "location": ["a", "b"]}
    fcst = xr.DataArray([[0.0, 0.0], [0.0, 0.0]], dims=["time", "location"], coords=coords)
    obs = xr.DataArray([[5.0, 20.0], [0.0, 5.0]], dims=["time", "location"], coords=coords)

    result = seeps(fcst, obs, xr.DataArray(0.4), xr.DataArray(10.0), preserve_dims="time")

    # time 0: (5/6 + 10/3) / 2 = 25/12; time 1: (0 + 5/6) / 2 = 5/12
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [25 / 12, 5 / 12])


def test_weights():
    # scores are 5/6 and 10/3; (1*5/6 + 3*10/3) / 4 = 65/24
    result = _score([DRY, DRY], [LIGHT, HEAVY], 0.4, weights=_arr([1.0, 3.0]))
    np.testing.assert_allclose(result.values, 65 / 24)


@pytest.mark.parametrize("p1", [0.05, 0.9])
def test_climate_extremes_masked_by_default(p1):
    result = _score([DRY], [LIGHT], p1, preserve_dims="all")
    assert np.isnan(result.values).all()


@pytest.mark.parametrize(
    "p1, expected",
    [
        (0.1, 5 / 9),  # 0.5 * 1/0.9
        (0.85, 10 / 3),  # 0.5 * 1/0.15
    ],
)
def test_mask_limits_are_inclusive(p1, expected):
    result = _score([DRY], [LIGHT], p1)
    np.testing.assert_allclose(result.values, expected)


def test_mask_disabled_high_p1():
    # p1=0.9, p3=1/30; (dry, heavy) = 0.5 * (30 + 10) = 20
    result = _score([DRY], [HEAVY], 0.9, mask_clim_extremes=False)
    np.testing.assert_allclose(result.values, 20.0)


def test_mask_disabled_low_p1():
    # p1=0.05; (light, dry) = 0.5 * 1/0.05 = 10
    result = _score([LIGHT], [DRY], 0.05, mask_clim_extremes=False)
    np.testing.assert_allclose(result.values, 10.0)


def test_custom_mask_values():
    p1 = _arr([0.3, 0.5, 0.7])
    result = seeps(
        _arr([DRY] * 3),
        _arr([LIGHT] * 3),
        p1,
        xr.DataArray(10.0),
        lower_masked_value=0.4,
        upper_masked_value=0.6,
        preserve_dims="all",
    )
    # middle point: 0.5 * 1/0.5 = 1; outer points masked
    np.testing.assert_allclose(result.values, [np.nan, 1.0, np.nan])


def test_masked_points_excluded_from_mean():
    result = seeps(_arr([DRY, DRY]), _arr([LIGHT, LIGHT]), _arr([0.4, 0.9]), xr.DataArray(10.0))
    # only the first point counts: 0.5 * 1/0.6 = 5/6
    np.testing.assert_allclose(result.values, 5 / 6)


@pytest.mark.parametrize("p1", [-0.1, 1.1])
def test_prob_dry_out_of_range_raises(p1):
    with pytest.raises(ValueError):
        _score([DRY], [LIGHT], p1)


@pytest.mark.parametrize("p1", [0.0, 1.0])
def test_prob_dry_zero_or_one_warns(p1):
    with pytest.warns(Warning):
        _score([DRY], [LIGHT], p1)


def test_documented_example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], dims=["time", "location"], coords=coords)
    obs = xr.DataArray([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]], dims=["time", "location"], coords=coords)
    p1 = xr.DataArray([0.5, 0.7, 0.9], dims=["location"], coords={"location": ["A", "B", "C"]})
    threshold = xr.DataArray([14.0, 18.0, 6.0], dims=["location"], coords={"location": ["A", "B", "C"]})

    result = seeps(fcst, obs, p1, threshold)

    # C is masked (0.9 > 0.85). A at time 1 is (dry, light) = 0.5 * 1/0.5 = 1;
    # the other three unmasked points are correct. Mean = 1/4
    np.testing.assert_allclose(result.values, 0.25)


# LOOKS WRONG: `obs` is described as "e.g., precipitation forecasts in mm", I would expect "precipitation observations in mm", because this argument holds the observed values that forecasts are verified against.

# NOT SETTLED: handling of a missing (NaN) value in `fcst` or `obs` is not stated; should that point be NaN and left out of the mean, or should the NaN propagate to the reduced score?
