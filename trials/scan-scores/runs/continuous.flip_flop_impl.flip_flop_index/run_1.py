import numpy as np
import pytest
import xarray as xr

from scores.continuous.flip_flop_impl import flip_flop_index


def _series(values, coords=None, dim="lead_day"):
    if coords is None:
        coords = list(range(1, len(values) + 1))
    return xr.DataArray(values, dims=[dim], coords={dim: coords})


def test_documented_example_value():
    result = flip_flop_index(_series([50, 20, 40, 80]), "lead_day")
    # (30 + 20 + 40 - (80 - 20)) / (4 - 2) = (90 - 60) / 2 = 15
    assert isinstance(result, xr.DataArray)
    assert result.dims == ()
    assert float(result) == pytest.approx(15.0)


def test_non_integer_result():
    result = flip_flop_index(_series([1, 5, 2, 8, 3]), "lead_day")
    # (4 + 3 + 6 + 5 - (8 - 1)) / 3 = 11 / 3
    assert float(result) == pytest.approx(11 / 3)


def test_three_points_with_negative_values():
    result = flip_flop_index(_series([-5.0, 5.0, -10.0]), "lead_day")
    # (10 + 15 - (5 - (-10))) / 1 = 10
    assert float(result) == pytest.approx(10.0)


@pytest.mark.parametrize("values", [[1, 2, 4, 8], [8, 4, 2, 1], [3, 3, 3, 3], [1, 1, 5, 5]])
def test_monotonic_sequences_give_zero(values):
    result = flip_flop_index(_series(values), "lead_day")
    # total absolute change equals max - min, so the numerator is 0
    assert float(result) == pytest.approx(0.0)


def test_multidimensional_input_collapses_only_sampling_dim():
    data = xr.DataArray(
        [[50, 1, 10], [20, 2, 30], [40, 3, 10], [80, 4, 30]],
        dims=["lead_day", "station"],
        coords={"lead_day": [1, 2, 3, 4], "station": ["a", "b", "c"]},
    )
    result = flip_flop_index(data, "lead_day")
    assert result.dims == ("station",)
    assert list(result.station.values) == ["a", "b", "c"]
    # a: (90 - 60) / 2 = 15
    # b: (3 - 3) / 2 = 0
    # c: (20 + 20 + 20 - 20) / 2 = 20
    np.testing.assert_allclose(result.values, [15.0, 0.0, 20.0])


def test_other_sampling_dim_name():
    result = flip_flop_index(_series([0, 10, 0, 10], dim="issue_time"), "issue_time")
    # (10 + 10 + 10 - 10) / 2 = 10
    assert float(result) == pytest.approx(10.0)


def test_input_is_not_modified():
    data = _series([350.0, 10.0, 350.0, 10.0])
    original = data.copy(deep=True)
    flip_flop_index(data, "lead_day", is_angular=True)
    xr.testing.assert_identical(data, original)


def test_selections_return_dataset():
    result = flip_flop_index(_series([50, 20, 40, 80]), "lead_day", days123=[1, 2, 3], all_days=[1, 2, 3, 4])
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == {"days123", "all_days"}
    # (30 + 20 - (50 - 20)) / 1 = 20
    assert float(result["days123"]) == pytest.approx(20.0)
    # (90 - 60) / 2 = 15
    assert float(result["all_days"]) == pytest.approx(15.0)


def test_selections_use_coordinate_values():
    data = _series([50, 20, 40, 80], coords=[10, 20, 30, 40])
    result = flip_flop_index(data, "lead_day", last_three=[20, 30, 40])
    # values 20, 40, 80 are monotonic: (60 - 60) / 1 = 0
    assert float(result["last_three"]) == pytest.approx(0.0)


def test_non_angular_treats_values_linearly():
    result = flip_flop_index(_series([355, 5, 15]), "lead_day")
    # (350 + 10 - (355 - 5)) / 1 = 10
    assert float(result) == pytest.approx(10.0)


def test_angular_steady_turn_across_north():
    result = flip_flop_index(_series([355, 5, 15]), "lead_day", is_angular=True)
    # circular steps 10 + 10, arc from 355 to 15 is 20: (20 - 20) / 1 = 0
    assert float(result) == pytest.approx(0.0)


def test_angular_oscillation_across_north():
    result = flip_flop_index(_series([350, 10, 350, 10]), "lead_day", is_angular=True)
    # circular steps 20 + 20 + 20, arc is 20: (60 - 20) / 2 = 20
    assert float(result) == pytest.approx(20.0)


def test_angular_with_selections():
    data = _series([350, 10, 350, 10])
    result = flip_flop_index(data, "lead_day", is_angular=True, first_three=[1, 2, 3])
    # (20 + 20 - 20) / 1 = 20
    assert float(result["first_three"]) == pytest.approx(20.0)


# NOT SETTLED: the range term for angular data spread around more than half the circle is not defined; should max - min be the smallest arc containing all directions, or the extent swept by the successive turns?
# NOT SETTLED: the treatment of a NaN within a sequence is not stated; should the index be NaN, or be computed from the remaining points?
