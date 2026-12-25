import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import kge

# Base case: obs = [1,2,3,4,5], fcst = [2,4,5,4,5]
# means: obs 15/5 = 3, fcst 20/5 = 4
# obs deviations [-2,-1,0,1,2], sum of squares 10
# fcst deviations [-2,0,1,0,1], sum of squares 6
# sum of cross products = 4+0+0+0+2 = 6
OBS = [1.0, 2.0, 3.0, 4.0, 5.0]
FCST = [2.0, 4.0, 5.0, 4.0, 5.0]
RHO = 6 / np.sqrt(10 * 6)  # = sqrt(0.6) = 0.774597
ALPHA = np.sqrt(6 / 10)  # sigma_f / sigma_o = 0.774597
BETA = 4 / 3  # mu_f / mu_o
GAMMA = ALPHA / BETA  # 0.580948


def _da(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["time"])


def _two_stations():
    # station 0 is the base case; station 1 has fcst = 2 * obs
    coords = {"station": [0, 1]}
    obs = xr.DataArray([OBS, OBS], dims=["station", "time"], coords=coords)
    fcst = xr.DataArray([FCST, [2.0, 4.0, 6.0, 8.0, 10.0]], dims=["station", "time"], coords=coords)
    return fcst, obs


def test_2009_default():
    # 1 - sqrt(0.050807 + 0.050807 + 0.111111) = 0.538779
    expected = 1 - np.sqrt((RHO - 1) ** 2 + (ALPHA - 1) ** 2 + (BETA - 1) ** 2)
    assert kge(_da(FCST), _da(OBS)).item() == pytest.approx(expected)


def test_2012_method():
    # 1 - sqrt(0.050807 + 0.175605 + 0.111111) = 0.419033
    expected = 1 - np.sqrt((RHO - 1) ** 2 + (GAMMA - 1) ** 2 + (BETA - 1) ** 2)
    assert kge(_da(FCST), _da(OBS), method="2012").item() == pytest.approx(expected)


@pytest.mark.parametrize("method, variability", [("2009", ALPHA), ("2012", GAMMA)])
def test_scaling_factors(method, variability):
    # each factor multiplies (term - 1) before squaring, in order rho, vr, beta
    # for 2009: 1 - sqrt(0.203227 + 0.457260 + 0.027778) = 0.170383
    expected = 1 - np.sqrt((2 * (RHO - 1)) ** 2 + (3 * (variability - 1)) ** 2 + (0.5 * (BETA - 1)) ** 2)
    result = kge(_da(FCST), _da(OBS), scaling_factors=[2.0, 3.0, 0.5], method=method)
    assert result.item() == pytest.approx(expected)


@pytest.mark.parametrize("method, name, variability", [("2009", "alpha", ALPHA), ("2012", "gamma", GAMMA)])
def test_components(method, name, variability):
    result = kge(_da(FCST), _da(OBS), include_components=True, method=method)
    assert set(result.data_vars) == {"kge", "rho", name, "beta"}
    assert result["rho"].item() == pytest.approx(RHO)  # 0.774597
    assert result[name].item() == pytest.approx(variability)  # 0.774597 or 0.580948
    assert result["beta"].item() == pytest.approx(BETA)  # 1.333333
    expected = 1 - np.sqrt((RHO - 1) ** 2 + (variability - 1) ** 2 + (BETA - 1) ** 2)
    assert result["kge"].item() == pytest.approx(expected)


@pytest.mark.parametrize("method", ["2009", "2012"])
def test_perfect_forecast(method):
    # rho = alpha = beta = gamma = 1, so KGE = 1 - 0 = 1
    assert kge(_da(OBS), _da(OBS), method=method).item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "fcst, method, expected",
    [
        # fcst = 2*obs: rho 1, alpha 2, beta 2, gamma 1
        ([2, 4, 6, 8, 10], "2009", 1 - np.sqrt(2)),  # 1 - sqrt(0+1+1)
        ([2, 4, 6, 8, 10], "2012", 0.0),  # 1 - sqrt(0+0+1)
        # fcst = obs+3: rho 1, alpha 1, beta 2, gamma 0.5
        ([4, 5, 6, 7, 8], "2009", 0.0),  # 1 - sqrt(0+0+1)
        ([4, 5, 6, 7, 8], "2012", 1 - np.sqrt(1.25)),  # 1 - sqrt(0+0.25+1)
        # fcst = 6-obs: rho -1, alpha 1, beta 1, gamma 1
        ([5, 4, 3, 2, 1], "2009", -1.0),  # 1 - sqrt(4+0+0)
        ([5, 4, 3, 2, 1], "2012", -1.0),  # 1 - sqrt(4+0+0)
    ],
)
def test_analytic_cases(fcst, method, expected):
    result = kge(_da(fcst), _da(OBS), method=method)
    assert result.item() == pytest.approx(expected, abs=1e-10)


def test_nans_removed_pairwise():
    # the last two pairs each have one NaN, leaving exactly the base case
    fcst = _da(FCST + [np.nan, 100.0])
    obs = _da(OBS + [50.0, np.nan])
    result = kge(fcst, obs, include_components=True)
    assert result["rho"].item() == pytest.approx(RHO)
    assert result["alpha"].item() == pytest.approx(ALPHA)
    assert result["beta"].item() == pytest.approx(BETA)
    # 1 - sqrt(0.050807 + 0.050807 + 0.111111) = 0.538779
    expected = 1 - np.sqrt((RHO - 1) ** 2 + (ALPHA - 1) ** 2 + (BETA - 1) ** 2)
    assert result["kge"].item() == pytest.approx(expected)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["station"]}, {"reduce_dims": ["time"]}])
def test_dimension_handling(kwargs):
    fcst, obs = _two_stations()
    result = kge(fcst, obs, **kwargs)
    assert result.dims == ("station",)
    first = 1 - np.sqrt((RHO - 1) ** 2 + (ALPHA - 1) ** 2 + (BETA - 1) ** 2)  # 0.538779
    second = 1 - np.sqrt(2)  # rho 1, alpha 2, beta 2
    np.testing.assert_allclose(result.values, [first, second])


def test_preserve_all_is_nan():
    result = kge(_da(FCST), _da(OBS), preserve_dims="all")
    assert result.shape == (5,)
    assert np.all(np.isnan(result.values))


@pytest.mark.parametrize("method", ["2009", "2012"])
def test_multidimensional_reduces_all_by_default(method):
    obs_values = np.array([[[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]], [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]]])
    fcst_values = np.array([[[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]], [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]]])
    dims = ["time", "lat", "lon"]
    # equation applied to all 12 pairs pooled; about 0.807 (2009) and 0.803 (2012)
    f, o = fcst_values.ravel(), obs_values.ravel()
    rho = np.corrcoef(f, o)[0, 1]
    beta = f.mean() / o.mean()
    variability = f.std() / o.std()
    if method == "2012":
        variability = variability / beta
    expected = 1 - np.sqrt((rho - 1) ** 2 + (variability - 1) ** 2 + (beta - 1) ** 2)
    result = kge(xr.DataArray(fcst_values, dims=dims), xr.DataArray(obs_values, dims=dims), method=method)
    assert result.item() == pytest.approx(expected)


# LOOKS WRONG: the example builds latitude `weights` that are never used, I would expect them to be removed, because the notes say the function takes no weights and readers may think the results are area-weighted.
