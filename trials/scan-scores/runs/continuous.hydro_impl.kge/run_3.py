import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import kge

# Base data: obs = [1, 2, 3, 4], fcst = [2, 4, 5, 9]
# mean_obs = 10/4 = 2.5, mean_fcst = 20/4 = 5
# obs deviations  = [-1.5, -0.5, 0.5, 1.5], sum of squares = 5
# fcst deviations = [-3, -1, 0, 4],         sum of squares = 26
# sum of cross products = 4.5 + 0.5 + 0 + 6 = 11
OBS = [1.0, 2.0, 3.0, 4.0]
FCST = [2.0, 4.0, 5.0, 9.0]
RHO = 11 / np.sqrt(5 * 26)  # cross / sqrt(SS_obs * SS_fcst)
ALPHA = np.sqrt(26 / 5)  # std_fcst / std_obs; the degrees of freedom cancel
BETA = 2.0  # 5 / 2.5
GAMMA = np.sqrt(26 / 5) / 2  # alpha / beta


def _da(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["t"])


def _expected(rho, vr, beta, s=(1.0, 1.0, 1.0)):
    # 1 - sqrt((s0*(rho-1))^2 + (s1*(vr-1))^2 + (s2*(beta-1))^2)
    return 1 - np.sqrt((s[0] * (rho - 1)) ** 2 + (s[1] * (vr - 1)) ** 2 + (s[2] * (beta - 1)) ** 2)


def test_default_is_2009():
    # 1 - sqrt((RHO-1)^2 + (ALPHA-1)^2 + (2-1)^2)
    result = kge(_da(FCST), _da(OBS))
    np.testing.assert_allclose(result.values, _expected(RHO, ALPHA, BETA))


@pytest.mark.parametrize("method, vr", [("2009", ALPHA), ("2012", GAMMA)])
def test_method_selects_variability_term(method, vr):
    # 2009 uses alpha = sqrt(26/5); 2012 uses gamma = sqrt(26/5)/2
    result = kge(_da(FCST), _da(OBS), method=method)
    np.testing.assert_allclose(result.values, _expected(RHO, vr, BETA))


@pytest.mark.parametrize("method, name, vr", [("2009", "alpha", ALPHA), ("2012", "gamma", GAMMA)])
def test_components(method, name, vr):
    # rho = 11/sqrt(130), beta = 2, variability term as above
    result = kge(_da(FCST), _da(OBS), method=method, include_components=True)
    assert set(result.data_vars) == {"kge", "rho", name, "beta"}
    np.testing.assert_allclose(result["rho"].values, RHO)
    np.testing.assert_allclose(result[name].values, vr)
    np.testing.assert_allclose(result["beta"].values, BETA)
    np.testing.assert_allclose(result["kge"].values, _expected(RHO, vr, BETA))


@pytest.mark.parametrize("method, vr", [("2009", ALPHA), ("2012", GAMMA)])
def test_scaling_factors_order(method, vr):
    # factors apply to (rho, variability, beta) in that order: (2, 3, 0.5)
    result = kge(_da(FCST), _da(OBS), method=method, scaling_factors=[2.0, 3.0, 0.5])
    np.testing.assert_allclose(result.values, _expected(RHO, vr, BETA, (2.0, 3.0, 0.5)))


@pytest.mark.parametrize("method", ["2009", "2012"])
def test_perfect_forecast(method):
    # rho = alpha = beta = gamma = 1, so KGE = 1 - 0 = 1
    result = kge(_da(OBS), _da(OBS), method=method)
    np.testing.assert_allclose(result.values, 1.0, atol=1e-7)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("2009", 1 - np.sqrt(2)),  # rho=1, alpha=2, beta=2: 1 - sqrt(0 + 1 + 1)
        ("2012", 0.0),  # rho=1, gamma=1, beta=2: 1 - sqrt(0 + 0 + 1)
    ],
)
def test_doubled_forecast(method, expected):
    result = kge(_da([2.0, 4.0, 6.0, 8.0]), _da(OBS), method=method)
    np.testing.assert_allclose(result.values, expected, atol=1e-7)


@pytest.mark.parametrize("method", ["2009", "2012"])
def test_reversed_forecast(method):
    # rho=-1, alpha=beta=gamma=1: 1 - sqrt((-2)^2) = -1
    result = kge(_da([4.0, 3.0, 2.0, 1.0]), _da(OBS), method=method)
    np.testing.assert_allclose(result.values, -1.0)


def test_only_pairs_with_both_values_are_used():
    # The two appended pairs each have a NaN, leaving exactly the base data
    fcst = _da(FCST + [np.nan, 100.0])
    obs = _da(OBS + [50.0, np.nan])
    result = kge(fcst, obs)
    np.testing.assert_allclose(result.values, _expected(RHO, ALPHA, BETA))


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "t"}, {"preserve_dims": "site"}])
def test_dimension_handling(kwargs):
    # site 0 is the base data; site 1 is a perfect forecast (KGE = 1)
    fcst = xr.DataArray(np.array([FCST, OBS]), dims=["site", "t"], coords={"site": [0, 1]})
    obs = xr.DataArray(np.array([OBS, OBS]), dims=["site", "t"], coords={"site": [0, 1]})
    result = kge(fcst, obs, **kwargs)
    assert result.dims == ("site",)
    np.testing.assert_allclose(result.values, [_expected(RHO, ALPHA, BETA), 1.0])


def test_preserve_all_gives_nan():
    # a single point has zero standard deviation, so the score is undefined
    result = kge(_da(FCST), _da(OBS), preserve_dims="all")
    assert result.shape == (4,)
    assert np.all(np.isnan(result.values))


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # pooled: rho = 9.69/sqrt(8.78 * 12.249167) = 0.934379
        # alpha = sqrt(12.249167/8.78) = 1.181152, beta = 27.5/27.6 = 0.996377
        # 1 - sqrt(0.004306 + 0.032816 + 0.000013) = 0.807294
        ({}, 0.807294),
        # gamma = 1.181152/0.996377 = 1.185447
        # 1 - sqrt(0.004306 + 0.034391 + 0.000013) = 0.803251
        ({"method": "2012"}, 0.803251),
        # 1 - sqrt(0.25*0.004306 + 0.032816 + 2.25*0.000013) = 0.815820
        ({"scaling_factors": [0.5, 1.0, 1.5]}, 0.815820),
    ],
)
def test_documented_example_data(kwargs, expected):
    obs = xr.DataArray(
        [[[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]], [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]]],
        dims=["time", "lat", "lon"],
    )
    fcst = xr.DataArray(
        [[[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]], [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]]],
        dims=["time", "lat", "lon"],
    )
    result = kge(fcst, obs, **kwargs)
    np.testing.assert_allclose(result.values, expected, atol=2e-6)
