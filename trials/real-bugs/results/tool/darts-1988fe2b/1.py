import numpy as np
import pandas as pd
import pytest

from darts.dataprocessing.transformers.invertible_data_transformer import (
    InvertibleDataTransformer,
)
from darts.timeseries import TimeSeries


def make_series(values, start=0, components=None):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    times = pd.RangeIndex(start=start, stop=start + len(values))
    return TimeSeries(times, values, components=components)


def with_new_values(series, values):
    return TimeSeries(series.time_index, values, components=series.components)


class Affine(InvertibleDataTransformer):
    """forward: a * x + b, inverse: (x - b) / a"""

    def __init__(self, a=2.0, b=3.0, **kwargs):
        self._a = a
        self._b = b
        super().__init__(**kwargs)

    @staticmethod
    def ts_transform(series, params, *args, **kwargs):
        a, b = params["fixed"]["_a"], params["fixed"]["_b"]
        return with_new_values(series, a * series.values() + b)

    @staticmethod
    def ts_inverse_transform(series, params, *args, **kwargs):
        a, b = params["fixed"]["_a"], params["fixed"]["_b"]
        return with_new_values(series, (series.values() - b) / a)


class ExtraArgs(InvertibleDataTransformer):
    """inverse: (x - offset) / scale, both supplied at call time"""

    @staticmethod
    def ts_transform(series, params, *args, **kwargs):
        return series

    @staticmethod
    def ts_inverse_transform(series, params, *args, **kwargs):
        offset = args[0]
        scale = kwargs["scale"]
        return with_new_values(series, (series.values() - offset) / scale)


class MaskAsKwarg(InvertibleDataTransformer):
    """applies the mask manually: subtracts 1 from the selected components"""

    @staticmethod
    def ts_transform(series, params, *args, **kwargs):
        return series

    @staticmethod
    def ts_inverse_transform(series, params, *args, **kwargs):
        mask = kwargs["component_mask"]
        values = series.values().copy()
        values[:, mask] -= 1.0
        return with_new_values(series, values)


class Integrate(InvertibleDataTransformer):
    """inverse of first differences: last insample value before series + cumsum"""

    def __init__(self):
        super().__init__(uses_insample=True)

    @staticmethod
    def ts_transform(series, params, *args, **kwargs):
        return series

    @staticmethod
    def ts_inverse_transform(series, params, *args, **kwargs):
        insample = kwargs["insample"]
        position = list(insample.time_index).index(series.time_index[0] - 1)
        last = insample.values()[position]
        return with_new_values(series, last + np.cumsum(series.values(), axis=0))


def assert_series(result, expected, start=0):
    expected = np.asarray(expected, dtype=float)
    if expected.ndim == 1:
        expected = expected.reshape(-1, 1)
    assert isinstance(result, TimeSeries)
    np.testing.assert_allclose(result.values(), expected)
    assert list(result.time_index) == list(range(start, start + len(expected)))


def test_single_series_is_inverted():
    result = Affine().inverse_transform(make_series([3, 5, 7]))
    # (3-3)/2=0, (5-3)/2=1, (7-3)/2=2
    assert_series(result, [0, 1, 2])


def test_round_trip_recovers_original():
    transformer = Affine()
    original = make_series([0, 0.25, 0.5, 0.75, 1])
    result = transformer.inverse_transform(transformer.transform(original))
    # ((2x+3)-3)/2 = x
    assert_series(result, [0, 0.25, 0.5, 0.75, 1])


def test_sequence_returns_list_in_same_order():
    result = Affine().inverse_transform([make_series([3, 5]), make_series([9, 11])])
    assert isinstance(result, list)
    assert len(result) == 2
    # (3-3)/2=0, (5-3)/2=1
    assert_series(result[0], [0, 1])
    # (9-3)/2=3, (11-3)/2=4
    assert_series(result[1], [3, 4])


def test_list_of_lists_keeps_nesting():
    data = [
        [make_series([3]), make_series([5], start=1)],
        [make_series([7])],
    ]
    result = Affine().inverse_transform(data)
    assert isinstance(result, list)
    assert [len(inner) for inner in result] == [2, 1]
    # (3-3)/2=0
    assert_series(result[0][0], [0])
    # (5-3)/2=1
    assert_series(result[0][1], [1], start=1)
    # (7-3)/2=2
    assert_series(result[1][0], [2])


def test_args_and_kwargs_are_forwarded():
    result = ExtraArgs().inverse_transform(make_series([9, 13]), 1.0, scale=4.0)
    # (9-1)/4=2, (13-1)/4=3
    assert_series(result, [2, 3])


def test_component_mask_transforms_only_selected_components():
    series = make_series([[3, 100, 7], [5, 200, 9]], components=["x", "y", "z"])
    result = Affine().inverse_transform(
        series, component_mask=np.array([True, False, True])
    )
    # x: (3-3)/2=0, (5-3)/2=1; y untouched; z: (7-3)/2=2, (9-3)/2=3
    assert_series(result, [[0, 100, 2], [1, 200, 3]])
    assert list(result.components) == ["x", "y", "z"]


def test_component_mask_passed_through_when_not_auto_masking():
    series = make_series([[10, 20], [30, 40]])
    result = MaskAsKwarg(mask_components=False).inverse_transform(
        series, component_mask=np.array([False, True])
    )
    # first column untouched; second: 20-1=19, 40-1=39
    assert_series(result, [[10, 19], [30, 39]])


@pytest.mark.parametrize("columns", ["y", ["y"]])
def test_columns_restricts_inverse_transform(columns):
    series = make_series([[100, 5], [200, 7]], components=["x", "y"])
    result = Affine(columns=columns).inverse_transform(series)
    # x untouched; y: (5-3)/2=1, (7-3)/2=2
    assert_series(result, [[100, 1], [200, 2]])
    assert list(result.components) == ["x", "y"]


def test_parallel_params_true_uses_params_by_position():
    transformer = Affine(a=[2.0, 4.0], b=[1.0, 3.0], parallel_params=True)
    result = transformer.inverse_transform([make_series([9]), make_series([11])])
    # (9-1)/2=4
    assert_series(result[0], [4])
    # (11-3)/4=2
    assert_series(result[1], [2])


def test_parallel_params_named_only_varies_those():
    transformer = Affine(a=[2.0, 4.0], b=1.0, parallel_params=["_a"])
    result = transformer.inverse_transform([make_series([9]), make_series([9])])
    # (9-1)/2=4
    assert_series(result[0], [4])
    # (9-1)/4=2
    assert_series(result[1], [2])


def test_series_idx_int_selects_params():
    transformer = Affine(a=[2.0, 4.0, 8.0], b=1.0, parallel_params=["_a"])
    result = transformer.inverse_transform(make_series([17]), series_idx=2)
    # (17-1)/8=2
    assert_series(result, [2])


def test_series_idx_sequence_selects_params_per_series():
    transformer = Affine(a=[2.0, 4.0, 8.0], b=1.0, parallel_params=["_a"])
    result = transformer.inverse_transform(
        [make_series([17]), make_series([17])], series_idx=[2, 0]
    )
    # (17-1)/8=2
    assert_series(result[0], [2])
    # (17-1)/2=8
    assert_series(result[1], [8])


def test_list_of_lists_shares_params_within_inner_list():
    transformer = Affine(a=[2.0, 4.0], b=1.0, parallel_params=["_a"])
    result = transformer.inverse_transform([
        [make_series([9]), make_series([17])],
        [make_series([9]), make_series([17])],
    ])
    # a=2: (9-1)/2=4, (17-1)/2=8
    assert_series(result[0][0], [4])
    assert_series(result[0][1], [8])
    # a=4: (9-1)/4=2, (17-1)/4=4
    assert_series(result[1][0], [2])
    assert_series(result[1][1], [4])


def test_insample_is_passed_for_single_series():
    insample = make_series([4, 10])
    forecast = make_series([1, 2, 3], start=2)
    result = Integrate().inverse_transform(forecast, insample=insample)
    # 10+1=11, 11+2=13, 13+3=16
    assert_series(result, [11, 13, 16], start=2)


def test_insample_is_matched_to_series_in_sequence():
    result = Integrate().inverse_transform(
        [make_series([1, 1], start=2), make_series([2, 2], start=2)],
        insample=[make_series([0, 10]), make_series([0, 20])],
    )
    # 10+1=11, 11+1=12
    assert_series(result[0], [11, 12], start=2)
    # 20+2=22, 22+2=24
    assert_series(result[1], [22, 24], start=2)


def test_insample_is_shared_within_inner_list():
    result = Integrate().inverse_transform(
        [
            [make_series([1], start=2), make_series([2], start=3)],
            [make_series([3], start=2)],
        ],
        insample=[make_series([0, 10, 15]), make_series([0, 20])],
    )
    # value at t=1 is 10: 10+1=11
    assert_series(result[0][0], [11], start=2)
    # value at t=2 is 15: 15+2=17
    assert_series(result[0][1], [17], start=3)
    # value at t=1 is 20: 20+3=23
    assert_series(result[1][0], [23], start=2)


# LOOKS WRONG: `parallel_params` says each parameter sequence's length should equal "the number of parallel jobs", I would expect the number of series, because parallel jobs are set by `n_jobs` (default 1) while parameters are selected per series via `series_idx`.
# NOT SETTLED: `columns` together with `component_mask`, should the call transform their intersection, let one override the other, or be rejected?
# NOT SETTLED: `insample` with `component_mask` or `columns`, should `insample` be restricted to the same components as `series` before reaching `ts_inverse_transform`?
