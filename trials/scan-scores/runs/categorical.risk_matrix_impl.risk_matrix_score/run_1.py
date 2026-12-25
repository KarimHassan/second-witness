import numpy as np
import pytest
import xarray as xr

from scores.categorical.risk_matrix_impl import risk_matrix_score

SEV = "severity"
PT = "probability_threshold"


def make_weights():
    # Rows are thresholds, columns are severities. All weights differ.
    # w(a, 0.2)=1, w(b, 0.2)=2, w(a, 0.6)=5, w(b, 0.6)=11
    return xr.DataArray(
        [[1, 2], [5, 11]],
        dims=[PT, SEV],
        coords={PT: [0.2, 0.6], SEV: ["a", "b"]},
    )


def make_cases(values):
    return xr.DataArray(
        values,
        dims=["time", SEV],
        coords={"time": np.arange(len(values)), SEV: ["a", "b"]},
    )


def two_cases():
    fcst = make_cases([[0.7, 0.4], [0.1, 0.9]])
    obs = make_cases([[0, 1], [1, 0]])
    return fcst, obs


def score(fcst, obs, dw=None, **kwargs):
    if dw is None:
        dw = make_weights()
    return risk_matrix_score(fcst, obs, dw, SEV, PT, **kwargs)


def test_documented_example():
    dw = xr.DataArray(
        [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
        dims=[PT, SEV],
        coords={PT: [0.1, 0.3, 0.5], SEV: ["MOD+", "SEV+", "EXT"]},
    )
    coords = {"time": [0, 1], SEV: ["MOD+", "SEV+", "EXT"]}
    fcst = xr.DataArray([[0.45, 0.22, 0.05], [0.65, 0.32, 0.09]], dims=["time", SEV], coords=coords)
    obs = xr.DataArray([[1, 1, 0], [1, 0, 0]], dims=["time", SEV], coords=coords)
    # t0: 1*(1-0.5) + 2*((1-0.3)+(1-0.5)) + 0 = 0.5 + 2.4 = 2.9
    # t1: 0 + 2*(0.1+0.3) + 0 = 0.8
    # mean: (2.9+0.8)/2 = 1.85
    np.testing.assert_allclose(score(fcst, obs, dw).values, 1.85)


def test_each_case_with_asymmetric_weights():
    fcst, obs = two_cases()
    result = score(fcst, obs, preserve_dims=["time"])
    # t0: a false alarms: 1*0.2 + 5*0.6 = 3.2; b miss at 0.6: 11*0.4 = 4.4; total 7.6
    # t1: a misses: 1*0.8 + 5*0.4 = 2.8; b false alarms: 2*0.2 + 11*0.6 = 7.0; total 9.8
    np.testing.assert_allclose(result.transpose("time").values, [7.6, 9.8])


def test_default_reduces_all_dims():
    fcst, obs = two_cases()
    result = score(fcst, obs)
    assert result.dims == ()
    # (7.6 + 9.8)/2 = 8.7
    np.testing.assert_allclose(result.values, 8.7)


def test_reduce_dims_all():
    fcst, obs = two_cases()
    # (7.6 + 9.8)/2 = 8.7
    np.testing.assert_allclose(score(fcst, obs, reduce_dims="all").values, 8.7)


def test_preserve_dims_all_still_sums_severity_and_threshold():
    fcst, obs = two_cases()
    result = score(fcst, obs, preserve_dims="all")
    assert set(result.dims) == {"time"}
    # per-case totals 7.6 and 9.8, derived in the asymmetric-weights test
    np.testing.assert_allclose(result.values, [7.6, 9.8])


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["station"]}, {"reduce_dims": ["time"]}])
def test_mean_over_one_of_two_case_dims(kwargs):
    fcst, obs = two_cases()
    # station 0 has cases (t0, t1); station 1 has case t1 twice
    fcst2 = xr.concat([fcst, fcst.isel(time=[1, 1]).assign_coords(time=[0, 1])], dim="station")
    obs2 = xr.concat([obs, obs.isel(time=[1, 1]).assign_coords(time=[0, 1])], dim="station")
    result = score(fcst2, obs2, **kwargs)
    assert result.dims == ("station",)
    # station 0: (7.6+9.8)/2 = 8.7; station 1: (9.8+9.8)/2 = 9.8
    np.testing.assert_allclose(result.values, [8.7, 9.8])


def test_case_weights_give_weighted_mean():
    fcst, obs = two_cases()
    w = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [0, 1]})
    # (1*7.6 + 3*9.8)/(1+3) = 37.0/4 = 9.25
    np.testing.assert_allclose(score(fcst, obs, weights=w).values, 9.25)


@pytest.mark.parametrize(
    "assignment, observed, expected",
    [
        # f = (0.2, 0.6), each exactly on a threshold. Follows the documented equation.
        # lower, y=0, f>=p: a: 1*0.2; b: 2*0.2 + 11*0.6 = 7.0; total 7.2
        ("lower", 0, 7.2),
        # upper, y=0, f>p: a: none; b: 2*0.2 = 0.4
        ("upper", 0, 0.4),
        # lower, y=1, f<p: a: 5*0.4 = 2.0; b: none
        ("lower", 1, 2.0),
        # upper, y=1, f<=p: a: 1*0.8 + 5*0.4 = 2.8; b: 11*0.4 = 4.4; total 7.2
        ("upper", 1, 7.2),
    ],
)
def test_forecast_on_threshold(assignment, observed, expected):
    fcst = make_cases([[0.2, 0.6]])
    obs = make_cases([[observed, observed]])
    result = score(fcst, obs, threshold_assignment=assignment)
    np.testing.assert_allclose(result.values, expected)


def test_default_threshold_assignment_is_lower():
    fcst = make_cases([[0.2, 0.6]])
    obs = make_cases([[0, 0]])
    # lower, y=0: 1*0.2 + 2*0.2 + 11*0.6 = 7.2
    np.testing.assert_allclose(score(fcst, obs).values, 7.2)


def test_perfect_forecast_scores_zero():
    obs = make_cases([[1, 0], [1, 1]])
    fcst = obs.astype(float)
    # f=1 when y=1 gives no misses; f=0 when y=0 gives no false alarms
    np.testing.assert_allclose(score(fcst, obs).values, 0.0)


def test_completely_wrong_forecast():
    obs = make_cases([[1, 1], [0, 0]])
    fcst = 1.0 - obs
    # all misses: 1*0.8 + 2*0.8 + 5*0.4 + 11*0.4 = 8.8
    # all false alarms: 1*0.2 + 2*0.2 + 5*0.6 + 11*0.6 = 10.2
    result = score(fcst, obs, preserve_dims=["time"])
    np.testing.assert_allclose(result.values, [8.8, 10.2])


def test_dimension_order_does_not_matter():
    fcst, obs = two_cases()
    result = score(fcst.transpose(SEV, "time"), obs, make_weights().transpose(SEV, PT))
    # same data as the two-case example: 8.7
    np.testing.assert_allclose(result.values, 8.7)


def test_dataset_inputs():
    fcst, obs = two_cases()
    result = score(xr.Dataset({"x": fcst}), xr.Dataset({"x": obs}))
    # same data as the two-case example: 8.7
    np.testing.assert_allclose(result["x"].values, 8.7)


@pytest.mark.parametrize("bad_value", [-0.1, 1.1])
def test_fcst_out_of_range_raises(bad_value):
    fcst, obs = two_cases()
    fcst[0, 0] = bad_value
    with pytest.raises(ValueError):
        score(fcst, obs)


def test_non_binary_obs_raises():
    fcst, obs = two_cases()
    obs[0, 0] = 2
    with pytest.raises(ValueError):
        score(fcst, obs)


@pytest.mark.parametrize("thresholds", [[0.0, 0.6], [0.2, 1.0]])
def test_threshold_not_strictly_inside_unit_interval_raises(thresholds):
    fcst, obs = two_cases()
    with pytest.raises(ValueError):
        score(fcst, obs, make_weights().assign_coords({PT: thresholds}))


@pytest.mark.parametrize("target", ["fcst", "obs", "decision_weights"])
def test_differing_severity_coords_raises(target):
    fcst, obs = two_cases()
    args = {"fcst": fcst, "obs": obs, "decision_weights": make_weights()}
    args[target] = args[target].assign_coords({SEV: ["a", "c"]})
    with pytest.raises(ValueError):
        risk_matrix_score(severity_dim=SEV, prob_threshold_dim=PT, **args)


@pytest.mark.parametrize("target", ["fcst", "obs", "decision_weights"])
def test_missing_severity_dim_raises(target):
    fcst, obs = two_cases()
    args = {"fcst": fcst, "obs": obs, "decision_weights": make_weights()}
    args[target] = args[target].rename({SEV: "other"})
    with pytest.raises(ValueError):
        risk_matrix_score(severity_dim=SEV, prob_threshold_dim=PT, **args)


def test_missing_prob_threshold_dim_raises():
    fcst, obs = two_cases()
    with pytest.raises(ValueError):
        score(fcst, obs, make_weights().rename({PT: "other"}))


def test_decision_weights_with_three_dims_raises():
    fcst, obs = two_cases()
    with pytest.raises(ValueError):
        score(fcst, obs, make_weights().expand_dims("extra"))


@pytest.mark.parametrize("dim", [SEV, PT])
def test_weights_with_forbidden_dim_raises(dim):
    fcst, obs = two_cases()
    w = xr.DataArray([1.0, 1.0], dims=[dim], coords={dim: make_weights()[dim].values})
    with pytest.raises(ValueError):
        score(fcst, obs, weights=w)


def test_invalid_threshold_assignment_raises():
    fcst, obs = two_cases()
    with pytest.raises(ValueError):
        score(fcst, obs, threshold_assignment="middle")


# LOOKS WRONG: the equation says "lower" counts f_i >= p_j as exceeding (threshold in the upper category), I would expect f_i > p_j because the argument text says "lower" puts the threshold in the lower (right closed) category; the boundary tests follow the equation, so one of the two statements needs correcting.

# NOT SETTLED: NaN observations are allowed, but should a NaN in one severity category make that whole forecast case NaN (and so be left out of the mean), or should only that category's terms be dropped?
