import numpy as np
import pytest
import xarray as xr

from scores.categorical.risk_matrix_impl import risk_matrix_score

SEV = "severity"
PROB = "probability_threshold"
CATS = ["MOD+", "SEV+", "EXT"]
PROBS = [0.1, 0.3, 0.5]


def make_dw(data=None):
    # rows are thresholds 0.1, 0.3, 0.5; columns are MOD+, SEV+, EXT
    if data is None:
        data = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    return xr.DataArray(data, dims=[PROB, SEV], coords={PROB: PROBS, SEV: CATS})


def make_cases(data):
    return xr.DataArray(data, dims=["time", SEV], coords={"time": [0, 1], SEV: CATS})


def example_fcst():
    return make_cases([[0.45, 0.22, 0.05], [0.65, 0.32, 0.09]])


def example_obs():
    return make_cases([[1, 1, 0], [1, 0, 0]])


def station_data():
    # Station A is the documented example; station B has f=0 and y=1 everywhere
    coords = {"station": ["A", "B"]}
    fcst = xr.concat([example_fcst(), example_fcst() * 0], dim="station").assign_coords(coords)
    obs = xr.concat([example_obs(), example_obs() * 0 + 1], dim="station").assign_coords(coords)
    return fcst, obs


def single(f, y, p=0.3, w=2.0, **kwargs):
    fcst = xr.DataArray([f], dims=[SEV], coords={SEV: ["MOD+"]})
    obs = xr.DataArray([y], dims=[SEV], coords={SEV: ["MOD+"]})
    dw = xr.DataArray([[w]], dims=[PROB, SEV], coords={PROB: [p], SEV: ["MOD+"]})
    return risk_matrix_score(fcst, obs, dw, SEV, PROB, **kwargs)


@pytest.mark.parametrize("assignment", ["lower", "upper"])
@pytest.mark.parametrize(
    "f, y, expected",
    [
        (0.6, 0, 0.6),  # false alarm: w * p = 2 * 0.3
        (0.1, 1, 1.4),  # miss: w * (1 - p) = 2 * 0.7
        (0.6, 1, 0.0),  # hit: no penalty
        (0.1, 0, 0.0),  # correct negative: no penalty
    ],
)
def test_single_decision_point(f, y, expected, assignment):
    result = single(f, y, threshold_assignment=assignment)
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize(
    "y, penalty",
    [
        (0, 0.6),  # w * p = 2 * 0.3
        (1, 1.4),  # w * (1 - p) = 2 * 0.7
    ],
)
def test_threshold_assignments_differ_on_the_threshold(y, penalty):
    # At f = p exactly one of the two assignments penalises and the other does not
    results = [float(single(0.3, y, threshold_assignment=a)) for a in ["lower", "upper"]]
    np.testing.assert_allclose(sorted(results), [0.0, penalty])


def test_documented_example():
    dw = make_dw([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    result = risk_matrix_score(example_fcst(), example_obs(), dw, SEV, PROB)
    # t0: MOD 1*0.5 + SEV 2*(0.7+0.5) = 2.9; t1: SEV 2*(0.1+0.3) = 0.8; mean = 1.85
    np.testing.assert_allclose(result.values, 1.85)


def test_asymmetric_decision_weights_per_case():
    result = risk_matrix_score(example_fcst(), example_obs(), make_dw(), SEV, PROB, preserve_dims="all")
    assert result.dims == ("time",)
    # t0: 7*0.5 + 5*0.7 + 8*0.5 = 11.0
    # t1: 2*0.1 + 5*0.3 = 1.7
    np.testing.assert_allclose(result.sel(time=[0, 1]).values, [11.0, 1.7])


def test_dimension_order_does_not_matter():
    result = risk_matrix_score(
        example_fcst().transpose(SEV, "time"), example_obs(), make_dw().transpose(SEV, PROB), SEV, PROB
    )
    # (11.0 + 1.7) / 2 = 6.35
    np.testing.assert_allclose(result.values, 6.35)


def test_case_weights():
    weights = xr.DataArray([3.0, 1.0], dims=["time"], coords={"time": [0, 1]})
    result = risk_matrix_score(example_fcst(), example_obs(), make_dw(), SEV, PROB, weights=weights)
    # (3*11.0 + 1*1.7) / (3 + 1) = 8.675
    np.testing.assert_allclose(result.values, 8.675)


@pytest.mark.parametrize(
    "kwargs, dim, labels, expected",
    [
        # A: (11.0+1.7)/2 = 6.35
        # B: 0.9*(1+2+3) + 0.7*(4+5+6) + 0.5*(7+8+9) = 5.4+10.5+12 = 27.9
        ({"preserve_dims": "station"}, "station", ["A", "B"], [6.35, 27.9]),
        ({"reduce_dims": "time"}, "station", ["A", "B"], [6.35, 27.9]),
        # t0: (11.0+27.9)/2 = 19.45; t1: (1.7+27.9)/2 = 14.8
        ({"preserve_dims": "time"}, "time", [0, 1], [19.45, 14.8]),
        ({"reduce_dims": "station"}, "time", [0, 1], [19.45, 14.8]),
    ],
)
def test_preserve_and_reduce_dims(kwargs, dim, labels, expected):
    fcst, obs = station_data()
    result = risk_matrix_score(fcst, obs, make_dw(), SEV, PROB, **kwargs)
    assert result.dims == (dim,)
    np.testing.assert_allclose(result.sel({dim: labels}).values, expected)


@pytest.mark.parametrize("kwargs", [{}, {"reduce_dims": "all"}])
def test_reduce_all(kwargs):
    fcst, obs = station_data()
    result = risk_matrix_score(fcst, obs, make_dw(), SEV, PROB, **kwargs)
    assert result.dims == ()
    # (6.35 + 27.9) / 2 = 17.125
    np.testing.assert_allclose(result.values, 17.125)


@pytest.mark.parametrize(
    "change",
    [
        {"fcst": example_fcst().isel({SEV: 0}, drop=True)},
        {"obs": example_obs().isel({SEV: 0}, drop=True)},
        {"decision_weights": make_dw().rename({SEV: "other"})},
        {"decision_weights": make_dw().rename({PROB: "other"})},
        {"decision_weights": make_dw().expand_dims("extra")},
        {"weights": xr.DataArray([1, 1, 1], dims=[SEV], coords={SEV: CATS})},
        {"weights": xr.DataArray([1, 1, 1], dims=[PROB], coords={PROB: PROBS})},
        {"fcst": example_fcst() + 0.5},
        {"fcst": example_fcst() - 0.5},
        {"obs": example_obs() * 0.5},
        {"decision_weights": make_dw().assign_coords({PROB: [0.0, 0.3, 0.5]})},
        {"decision_weights": make_dw().assign_coords({PROB: [0.1, 0.3, 1.0]})},
        {"fcst": example_fcst().assign_coords({SEV: ["a", "b", "c"]})},
        {"obs": example_obs().assign_coords({SEV: ["a", "b", "c"]})},
        {"decision_weights": make_dw().assign_coords({SEV: ["a", "b", "c"]})},
        {"threshold_assignment": "middle"},
    ],
)
def test_invalid_inputs_raise(change):
    args = {
        "fcst": example_fcst(),
        "obs": example_obs(),
        "decision_weights": make_dw(),
        "severity_dim": SEV,
        "prob_threshold_dim": PROB,
    }
    args.update(change)
    with pytest.raises(ValueError):
        risk_matrix_score(**args)


# LOOKS WRONG: the formula says "lower" penalises f_i >= p_j (y=0) and f_i < p_j (y=1), I would expect f_i > p_j and f_i <= p_j (with "upper" the reverse), because the argument text says "lower" puts the threshold in the lower (right closed) certainty category.

# NOT SETTLED: NaN in fcst or obs for one severity category: should the whole forecast case be NaN (and dropped from the mean), or only that category's term be omitted from the sum?
