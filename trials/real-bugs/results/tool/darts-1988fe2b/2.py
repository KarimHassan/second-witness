import numpy as np
import pandas as pd
import pytest

from darts.dataprocessing.transformers.invertible_data_transformer import (
    InvertibleDataTransformer,
)
from darts.timeseries import TimeSeries


class Affine(InvertibleDataTransformer):
    def __init__(self, a=2.0, **kwargs):
        self._a = a
        super().__init__(**kwargs)

    @staticmethod
    def ts_transform(series, params, **kwargs):
        return params["fixed"]["_a"] * series + kwargs.get("b", 0.0)

    @staticmethod
    def ts_inverse_transform(series, params, *args, **kwargs):
        b = args[0] if args else kwargs.get("b", 0.0)
        return (series - b) / params["fixed"]["_a"]


class MaskRecorder(InvertibleDataTransformer):
    def __init__(self):
        super().__init__(mask_components=False)

    @staticmethod
    def ts_transform(series, params, **kwargs):
        return series

    @staticmethod
    def ts_inverse_transform(series, params, *args, **kwargs):
        # Adds 100 only to the components selected by the mask it receives
        mask = kwargs["component_mask"]
        values = series.values().copy()
        values[:, mask] += 100.0
        return TimeSeries(
            times=series.time_index, values=values, components=series.components
        )


class AddLastInsample(InvertibleDataTransformer):
    def __init__(self):
        super().__init__(uses_insample=True)

    @staticmethod
    def ts_transform(series, params, **kwargs):
        return series

    @staticmethod
    def ts_inverse_transform(series, params, insample=None, **kwargs):
        # Adds the insample value found one step before the series starts
        position = insample.time_index.get_loc(series.start_time() - 1)
        return series + float(insample.values()[position, 0])


def make_series(values, start=0, components=None):
    values = np.array(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return TimeSeries(
        times=pd.RangeIndex(start, start + len(values)),
        values=values,
        components=components,
    )


def check(series, expected):
    expected = np.array(expected, dtype=float)
    if expected.ndim == 1:
        expected = expected[:, None]
    assert series.values().shape == expected.shape
    np.testing.assert_allclose(series.values(), expected)


def test_single_series_is_inverted():
    result = Affine(a=2.0).inverse_transform(make_series([3, 3.5, 4]), b=3.0)
    assert isinstance(result, TimeSeries)
    # (3-3)/2=0, (3.5-3)/2=0.25, (4-3)/2=0.5
    check(result, [0.0, 0.25, 0.5])


def test_round_trip_recovers_original():
    transformer = Affine(a=4.0)
    original = make_series([1, -2, 5])
    result = transformer.inverse_transform(
        transformer.transform(original, b=1.0), b=1.0
    )
    # (4x+1-1)/4 = x
    check(result, [1, -2, 5])


def test_positional_args_are_forwarded():
    result = Affine(a=2.0).inverse_transform(make_series([5, 7]), 1.0)
    # (5-1)/2=2, (7-1)/2=3
    check(result, [2, 3])


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_sequence_returns_list_in_order(n_jobs):
    result = Affine(a=2.0, n_jobs=n_jobs).inverse_transform([
        make_series([2, 4]),
        make_series([6, 8, 10]),
    ])
    assert isinstance(result, list)
    assert len(result) == 2
    check(result[0], [1, 2])  # 2/2, 4/2
    check(result[1], [3, 4, 5])  # 6/2, 8/2, 10/2


def test_nested_sequence_uses_parameters_of_outer_index():
    transformer = Affine(a=[2.0, 10.0], parallel_params=True)
    result = transformer.inverse_transform([
        [make_series([20]), make_series([40])],
        [make_series([60]), make_series([80])],
    ])
    assert [len(inner) for inner in result] == [2, 2]
    check(result[0][0], [10])  # 20/2
    check(result[0][1], [20])  # 40/2
    check(result[1][0], [6])  # 60/10
    check(result[1][1], [8])  # 80/10


def test_parallel_params_by_name():
    transformer = Affine(a=[2.0, 5.0], parallel_params=["_a"])
    result = transformer.inverse_transform([make_series([10]), make_series([10])])
    check(result[0], [5])  # 10/2
    check(result[1], [2])  # 10/5


def test_series_idx_int_selects_parameters():
    transformer = Affine(a=[2.0, 5.0], parallel_params=True)
    result = transformer.inverse_transform(make_series([10, 20]), series_idx=1)
    check(result, [2, 4])  # 10/5, 20/5


def test_series_idx_sequence_selects_parameters():
    transformer = Affine(a=[2.0, 5.0, 10.0], parallel_params=True)
    result = transformer.inverse_transform(
        [make_series([100]), make_series([100])], series_idx=[2, 0]
    )
    check(result[0], [10])  # 100/10
    check(result[1], [50])  # 100/2


def test_component_mask_keeps_unmasked_components():
    series = make_series([[2, 3, 4], [6, 7, 8]], components=["x", "y", "z"])
    result = Affine(a=2.0).inverse_transform(
        series, component_mask=np.array([True, False, True])
    )
    # x: 2/2, 6/2; y unchanged; z: 4/2, 8/2
    check(result, [[1, 3, 2], [3, 7, 4]])
    assert list(result.components) == ["x", "y", "z"]


def test_component_mask_passed_through_when_not_masking():
    series = make_series([[1, 2], [3, 4]])
    result = MaskRecorder().inverse_transform(
        series, component_mask=np.array([False, True])
    )
    # first column unchanged; second: 2+100, 4+100
    check(result, [[1, 102], [3, 104]])


@pytest.mark.parametrize("columns", ["y", ["y"]])
def test_columns_restricts_inverse_transform(columns):
    series = make_series([[2, 4], [6, 8]], components=["x", "y"])
    result = Affine(a=2.0, columns=columns).inverse_transform(series)
    # x unchanged; y: 4/2, 8/2
    check(result, [[2, 2], [6, 4]])
    assert list(result.components) == ["x", "y"]


def test_insample_single_series():
    result = AddLastInsample().inverse_transform(
        make_series([1, 2], start=3), insample=make_series([10, 20, 30])
    )
    check(result, [31, 32])  # 1+30, 2+30


def test_insample_sequence_is_matched_by_position():
    result = AddLastInsample().inverse_transform(
        [make_series([1], start=2), make_series([2], start=2)],
        insample=[make_series([10, 20]), make_series([30, 40])],
    )
    check(result[0], [21])  # 1+20
    check(result[1], [42])  # 2+40


def test_insample_nested_sequence_shares_insample_per_series():
    result = AddLastInsample().inverse_transform(
        [
            [make_series([1], start=2), make_series([2], start=2)],
            [make_series([3], start=2)],
        ],
        insample=[make_series([10, 20]), make_series([30, 40])],
    )
    check(result[0][0], [21])  # 1+20
    check(result[0][1], [22])  # 2+20
    check(result[1][0], [43])  # 3+40


# LOOKS WRONG: `parallel_params` says each parameter Sequence's length should equal the number of parallel jobs, I would expect the number of series, because `n_jobs` defaults to 1 and `series_idx` retrieves parameters by series position.

# NOT SETTLED: `component_mask` or `columns` with `insample`, should the same component selection also be applied to `insample` before it reaches `ts_inverse_transform`?
# NOT SETTLED: a single series with per-series parameters and no `series_idx`, should the parameters of the first series be used or must `series_idx` be given?
