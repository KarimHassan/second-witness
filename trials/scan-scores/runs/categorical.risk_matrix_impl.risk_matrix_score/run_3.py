import numpy as np
import pytest
import xarray as xr

from scores.categorical.risk_matrix_impl import risk_matrix_score

SEV = "severity"
PT = "probability_threshold"


def _doc_inputs():
    dw = xr.DataArray(
        [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
        dims=[PT, SEV],
        coords={PT: [0.1, 0.3, 0.5], SEV: ["MOD+", "SEV+", "EXT"]},
    )
    fcst = xr.DataArray(
        [[0.45, 0.22, 0.05], [0.65, 0.32, 0.09]],
        dims=["time", SEV],
        coords={"time": [0, 1], SEV: ["MOD+", "SEV+", "EXT"]},
    )
    obs = xr.DataArray(
        [[1, 1, 0], [1, 0, 0]],
        dims=["time", SEV],
        coords={"time": [0, 1], SEV: ["MOD+", "SEV+", "EXT"]},
    )
    return fcst, obs, dw


def _single(f, y, p=0.2, w=1.0, **kwargs):
    fcst = xr.DataArray([f], dims=[SEV], coords={SEV: ["a"]})
    obs = xr.DataArray([y], dims=[SEV], coords={SEV: ["a"]})
    dw = xr.DataArray([[w]], dims=[SEV, PT], coords={SEV: ["a"], PT: [p]})
    return risk_matrix_score(fcst, obs, dw, SEV, PT, **kwargs)


def _matrix_weights():
    return xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=[SEV, PT],
        coords={SEV: ["a", "b"], PT: [0.2, 0.6]},
    )


@pytest.mark.parametrize("assignment", ["lower", "upper"])
@pytest.mark.parametrize(
    "f, y, expected",
    [
        (0.7, 0, 0.2),  # false alarm: p = 0.2
        (0.1, 1, 0.8),  # miss: 1 - p = 1 - 0.2
        (0.7, 1, 0.0),  # hit: no penalty
        (0.1, 0, 0.0),  # correct negative: no penalty
    ],
)
def test_single_decision_point(assignment, f, y, expected):
    result = _single(f, y, threshold_assignment=assignment)
    np.testing.assert_allclose(result.values, expected)


def test_decision_weight_scales_score():
    # w * (1 - p) = 5 * (1 - 0.2) = 4.0
    np.testing.assert_allclose(_single(0.1, 1, w=5.0).values, 4.0)


def test_documented_example():
    fcst, obs, dw = _doc_inputs()
    # t0: MOD 1*0.5 + SEV 2*(0.7 + 0.5) + EXT 0 = 2.9
    # t1: MOD 0 + SEV 2*(0.1 + 0.3) + EXT 0 = 0.8
    # mean = (2.9 + 0.8) / 2 = 1.85
    result = risk_matrix_score(fcst, obs, dw, SEV, PT)
    np.testing.assert_allclose(result.values, 1.85)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["time"]}, {"preserve_dims": "all"}])
def test_preserve_dims(kwargs):
    fcst, obs, dw = _doc_inputs()
    result = risk_matrix_score(fcst, obs, dw, SEV, PT, **kwargs)
    assert result.dims == ("time",)
    # t0 = 0.5 + 2.4 = 2.9; t1 = 0.8
    np.testing.assert_allclose(result.sel(time=[0, 1]).values, [2.9, 0.8])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "all"}, {"reduce_dims": ["time"]}])
def test_reduce_dims(kwargs):
    fcst, obs, dw = _doc_inputs()
    result = risk_matrix_score(fcst, obs, dw, SEV, PT, **kwargs)
    # (2.9 + 0.8) / 2 = 1.85
    np.testing.assert_allclose(result.values, 1.85)


def test_weights_give_weighted_mean():
    fcst, obs, dw = _doc_inputs()
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [0, 1]})
    result = risk_matrix_score(fcst, obs, dw, SEV, PT, weights=weights)
    # (1*2.9 + 3*0.8) / (1 + 3) = 5.3 / 4 = 1.325
    np.testing.assert_allclose(result.values, 1.325)


@pytest.mark.parametrize("transpose", [False, True])
def test_weights_indexed_by_severity_and_threshold(transpose):
    dw = _matrix_weights()
    if transpose:
        dw = dw.transpose(PT, SEV)
    coords = {"time": [0, 1], SEV: ["a", "b"]}
    fcst = xr.DataArray([[0.4, 0.8], [0.1, 0.3]], dims=["time", SEV], coords=coords)
    obs = xr.DataArray([[0, 1], [1, 0]], dims=["time", SEV], coords=coords)
    result = risk_matrix_score(fcst, obs, dw, SEV, PT, preserve_dims=["time"])
    # t0: a false alarm at 0.2: 1*0.2; b hits both: 0 -> 0.2
    # t1: a misses both: 1*0.8 + 2*0.4 = 1.6; b false alarm at 0.2: 3*0.2 = 0.6 -> 2.2
    np.testing.assert_allclose(result.sel(time=[0, 1]).values, [0.2, 2.2])


def test_reduce_one_of_two_case_dims():
    coords = {"time": [0, 1], "station": [10, 20], SEV: ["a"]}
    fcst = xr.DataArray([[[0.7], [0.1]], [[0.7], [0.7]]], dims=["time", "station", SEV], coords=coords)
    obs = xr.DataArray([[[0], [1]], [[1], [0]]], dims=["time", "station", SEV], coords=coords)
    dw = xr.DataArray([[1.0]], dims=[SEV, PT], coords={SEV: ["a"], PT: [0.2]})
    result = risk_matrix_score(fcst, obs, dw, SEV, PT, reduce_dims=["station"])
    assert result.dims == ("time",)
    # t0: (0.2 + 0.8) / 2 = 0.5; t1: (0 + 0.2) / 2 = 0.1
    np.testing.assert_allclose(result.sel(time=[0, 1]).values, [0.5, 0.1])


@pytest.mark.parametrize("y", [0, 1])
def test_threshold_assignments_treat_boundary_oppositely(y):
    lower = float(_single(0.2, y, threshold_assignment="lower"))
    upper = float(_single(0.2, y, threshold_assignment="upper"))
    # At f = p = 0.2 one option penalises and the other does not.
    # The penalty is p = 0.2 if y = 0, or 1 - p = 0.8 if y = 1.
    expected = 0.8 if y == 1 else 0.2
    np.testing.assert_allclose(sorted([lower, upper]), [0.0, expected])


@pytest.mark.parametrize("y", [0, 1])
def test_default_threshold_assignment_is_lower(y):
    default = _single(0.2, y)
    lower = _single(0.2, y, threshold_assignment="lower")
    np.testing.assert_allclose(default.values, lower.values)


@pytest.mark.parametrize("f, y, p", [(-0.1, 0, 0.2), (1.1, 0, 0.2), (0.5, 0.5, 0.2), (0.5, 0, 1.2), (0.5, 0, -0.2)])
def test_invalid_values_raise(f, y, p):
    with pytest.raises(ValueError):
        _single(f, y, p=p)


def test_invalid_threshold_assignment_raises():
    with pytest.raises(ValueError):
        _single(0.5, 0, threshold_assignment="middle")


@pytest.mark.parametrize("which", ["fcst", "obs", "dw"])
def test_missing_severity_dim_raises(which):
    fcst, obs, dw = _doc_inputs()
    args = {"fcst": fcst, "obs": obs, "dw": dw}
    args[which] = args[which].rename({SEV: "other"})
    with pytest.raises(ValueError):
        risk_matrix_score(args["fcst"], args["obs"], args["dw"], SEV, PT)


def test_missing_threshold_dim_raises():
    fcst, obs, dw = _doc_inputs()
    with pytest.raises(ValueError):
        risk_matrix_score(fcst, obs, dw.rename({PT: "other"}), SEV, PT)


def test_three_dim_decision_weights_raises():
    fcst, obs, dw = _doc_inputs()
    with pytest.raises(ValueError):
        risk_matrix_score(fcst, obs, dw.expand_dims("extra"), SEV, PT)


@pytest.mark.parametrize("which", ["fcst", "obs", "dw"])
def test_differing_severity_coords_raise(which):
    fcst, obs, dw = _doc_inputs()
    args = {"fcst": fcst, "obs": obs, "dw": dw}
    args[which] = args[which].assign_coords({SEV: ["MOD+", "SEV+", "OTHER"]})
    with pytest.raises(ValueError):
        risk_matrix_score(args["fcst"], args["obs"], args["dw"], SEV, PT)


@pytest.mark.parametrize("dim, labels", [(SEV, ["MOD+", "SEV+", "EXT"]), (PT, [0.1, 0.3, 0.5])])
def test_forbidden_dim_in_weights_raises(dim, labels):
    fcst, obs, dw = _doc_inputs()
    weights = xr.DataArray([1.0, 1.0, 1.0], dims=[dim], coords={dim: labels})
    with pytest.raises(ValueError):
        risk_matrix_score(fcst, obs, dw, SEV, PT, weights=weights)


# LOOKS WRONG: the equation puts f_i = p_j in the upper category under "lower" (f_i >= p_j) and in the lower one under "upper", but the argument text ties the names to which category includes the threshold; I would expect "lower" to mean f_i > p_j (right closed), or the text to say the reverse, because the two readings give opposite scores at f_i = p_j.

# NOT SETTLED: a NaN in fcst or obs for only some severity categories of a case: should that case's score be NaN (and so left out of the mean), or the sum over the remaining categories?
