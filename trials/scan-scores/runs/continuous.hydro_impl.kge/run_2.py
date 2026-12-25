import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import kge

OBS = [1.0, 2.0, 3.0, 4.0, 5.0]
# obs: mean = 3, sum of squared deviations = 4+1+0+1+4 = 10
FCST_MIXED = [7.0, 4.0, 13.0, 10.0, 16.0]
# mean = 50/5 = 10; deviations [-3,-6,3,0,6], sum of squares = 90
# cross deviations = 6+6+0+0+12 = 24
# rho = 24/sqrt(10*90) = 0.8
# alpha = sqrt(90/10) = 3
# beta = 10/3
# gamma = alpha/beta = 0.9


def _da(values):
    return xr.DataArray(values, dims=["time"], coords={"time": np.arange(len(values))})


def _two_station():
    obs = xr.DataArray(
        [OBS, OBS],
        dims=["station", "time"],
        coords={"station": ["a", "b"], "time": np.arange(5)},
    )
    fcst = obs.copy(data=[[2.0, 4.0, 6.0, 8.0, 10.0], [2.0, 1.0, 4.0, 3.0, 5.0]])
    return fcst, obs


def test_perfect_forecast_is_one():
    # rho = alpha = beta = gamma = 1, so KGE = 1 - 0 = 1
    for method in ("2009", "2012"):
        result = kge(_da(OBS), _da(OBS), method=method)
        assert float(result) == pytest.approx(1.0)


def test_doubled_forecast_2009():
    # rho = 1, alpha = 2, beta = 2: KGE = 1 - sqrt(0 + 1 + 1)
    result = kge(_da([2 * v for v in OBS]), _da(OBS), method="2009")
    assert float(result) == pytest.approx(1 - np.sqrt(2))


def test_doubled_forecast_2012():
    # rho = 1, gamma = 2/2 = 1, beta = 2: KGE = 1 - sqrt(0 + 0 + 1) = 0
    result = kge(_da([2 * v for v in OBS]), _da(OBS), method="2012")
    assert float(result) == pytest.approx(0.0, abs=1e-12)


def test_reversed_forecast():
    # rho = -1, alpha = 1, beta = 1: KGE = 1 - sqrt((-2)^2) = -1
    result = kge(_da(OBS[::-1]), _da(OBS))
    assert float(result) == pytest.approx(-1.0)


def test_default_method_is_2009():
    # 1 - sqrt((-0.2)^2 + 2^2 + (7/3)^2)
    expected = 1 - np.sqrt(0.04 + 4.0 + 49.0 / 9.0)
    result = kge(_da(FCST_MIXED), _da(OBS))
    assert float(result) == pytest.approx(expected)


def test_modified_2012():
    # 1 - sqrt((-0.2)^2 + (-0.1)^2 + (7/3)^2)
    expected = 1 - np.sqrt(0.04 + 0.01 + 49.0 / 9.0)
    result = kge(_da(FCST_MIXED), _da(OBS), method="2012")
    assert float(result) == pytest.approx(expected)


def test_scaling_factors_2009():
    # (2*-0.2)^2 = 0.16, (3*2)^2 = 36, (4*7/3)^2 = 784/9
    expected = 1 - np.sqrt(0.16 + 36.0 + 784.0 / 9.0)
    result = kge(_da(FCST_MIXED), _da(OBS), scaling_factors=[2.0, 3.0, 4.0])
    assert float(result) == pytest.approx(expected)


def test_scaling_factors_2012():
    # (2*-0.2)^2 = 0.16, (3*-0.1)^2 = 0.09, (4*7/3)^2 = 784/9
    expected = 1 - np.sqrt(0.16 + 0.09 + 784.0 / 9.0)
    result = kge(_da(FCST_MIXED), _da(OBS), scaling_factors=[2.0, 3.0, 4.0], method="2012")
    assert float(result) == pytest.approx(expected)


def test_components_2009():
    result = kge(_da(FCST_MIXED), _da(OBS), include_components=True)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == {"kge", "rho", "alpha", "beta"}
    assert float(result["rho"]) == pytest.approx(0.8)  # 24/sqrt(900)
    assert float(result["alpha"]) == pytest.approx(3.0)  # sqrt(90/10)
    assert float(result["beta"]) == pytest.approx(10.0 / 3.0)  # 10/3
    # 1 - sqrt(0.04 + 4 + 49/9)
    assert float(result["kge"]) == pytest.approx(1 - np.sqrt(0.04 + 4.0 + 49.0 / 9.0))


def test_components_2012():
    result = kge(_da(FCST_MIXED), _da(OBS), include_components=True, method="2012")
    assert set(result.data_vars) == {"kge", "rho", "gamma", "beta"}
    assert float(result["rho"]) == pytest.approx(0.8)  # 24/sqrt(900)
    assert float(result["gamma"]) == pytest.approx(0.9)  # 3 / (10/3)
    assert float(result["beta"]) == pytest.approx(10.0 / 3.0)  # 10/3
    # 1 - sqrt(0.04 + 0.01 + 49/9)
    assert float(result["kge"]) == pytest.approx(1 - np.sqrt(0.04 + 0.01 + 49.0 / 9.0))


def test_nans_are_removed_pairwise():
    # Only the first five pairs are complete, so the result equals the mixed case
    obs = _da(OBS + [np.nan, 100.0, np.nan])
    fcst = _da(FCST_MIXED + [50.0, np.nan, np.nan])
    expected = 1 - np.sqrt(0.04 + 4.0 + 49.0 / 9.0)
    assert float(kge(fcst, obs)) == pytest.approx(expected)


def test_preserve_dims():
    fcst, obs = _two_station()
    result = kge(fcst, obs, preserve_dims=["station"])
    assert result.dims == ("station",)
    # a: 1 - sqrt(0 + 1 + 1)
    assert float(result.sel(station="a")) == pytest.approx(1 - np.sqrt(2))
    # b: rho = 8/10, alpha = beta = 1, so 1 - 0.2 = 0.8
    assert float(result.sel(station="b")) == pytest.approx(0.8)


def test_reduce_dims():
    fcst, obs = _two_station()
    result = kge(fcst, obs, reduce_dims=["time"])
    assert result.dims == ("station",)
    # a: 1 - sqrt(2); b: 1 - 0.2
    assert float(result.sel(station="a")) == pytest.approx(1 - np.sqrt(2))
    assert float(result.sel(station="b")) == pytest.approx(0.8)


def test_all_dims_reduced_by_default():
    fcst, obs = _two_station()
    # pooled obs: mean 3, sum of squares 20
    # pooled fcst: mean 45/10 = 4.5, sum of squares 275 - 10*4.5^2 = 72.5
    # cross sum = 163 - 10*3*4.5 = 28
    rho = 28.0 / np.sqrt(20.0 * 72.5)
    alpha = np.sqrt(72.5 / 20.0)
    beta = 4.5 / 3.0
    expected = 1 - np.sqrt((rho - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    result = kge(fcst, obs)
    assert result.dims == ()
    assert float(result) == pytest.approx(expected)


def test_preserve_all_gives_nan():
    fcst, obs = _two_station()
    result = kge(fcst, obs, preserve_dims="all")
    assert set(result.dims) == {"station", "time"}
    assert result.sizes["station"] == 2
    assert result.sizes["time"] == 5
    assert np.all(np.isnan(result.values))
