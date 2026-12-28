import numpy as np
import pandas as pd
import pytest

from xarray.core.utils import get_valid_numpy_dtype


@pytest.mark.parametrize(
    "dtype",
    [
        "bool",
        "int8",
        "int32",
        "int64",
        "uint64",
        "float32",
        "float64",
        "complex128",
        "datetime64[ns]",
        "timedelta64[ns]",
        "U3",
        "S3",
        "object",
    ],
)
def test_numpy_array_keeps_its_dtype(dtype):
    array = np.zeros(2, dtype=dtype)
    result = get_valid_numpy_dtype(array)
    assert isinstance(result, np.dtype)
    # An ndarray's dtype is already numpy compatible: expected = input dtype.
    assert result == np.dtype(dtype)


@pytest.mark.parametrize(
    "dtype", ["int32", "int64", "uint64", "float32", "float64"]
)
def test_numeric_index_keeps_its_numpy_dtype(dtype):
    index = pd.Index(np.array([1, 2, 3], dtype=dtype))
    result = get_valid_numpy_dtype(index)
    assert isinstance(result, np.dtype)
    # The Index already holds a numpy dtype: expected = index.dtype.
    assert result == index.dtype


def test_boolean_index():
    index = pd.Index(np.array([True, False]))
    result = get_valid_numpy_dtype(index)
    assert isinstance(result, np.dtype)
    # A boolean Index is stored as bool or object: expected = index.dtype.
    assert result == index.dtype


def test_datetime_index():
    index = pd.DatetimeIndex(["2000-01-01", "2000-01-02"])
    result = get_valid_numpy_dtype(index)
    assert isinstance(result, np.dtype)
    # Naive datetimes have a numpy datetime64 dtype: expected = index.dtype.
    assert result == index.dtype


def test_timedelta_index():
    index = pd.TimedeltaIndex(["1D", "2D"])
    result = get_valid_numpy_dtype(index)
    assert isinstance(result, np.dtype)
    # Timedeltas have a numpy timedelta64 dtype: expected = index.dtype.
    assert result == index.dtype


def test_object_index():
    index = pd.Index([1, "a", 2.5], dtype=object)
    result = get_valid_numpy_dtype(index)
    # Mixed values can only be held by object: expected = dtype("O").
    assert result == np.dtype(object)


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(["a", "bb", "ccc"]),
        pd.CategoricalIndex(["a", "b", "a"]),
        pd.CategoricalIndex([10, 20, 10]),
        pd.period_range("2000-01", periods=3, freq="M"),
        pd.interval_range(start=0, end=3),
        pd.MultiIndex.from_product([["a", "b"], [1, 2]]),
    ],
    ids=["string", "categorical_str", "categorical_int", "period", "interval", "multi"],
)
def test_index_dtype_is_numpy_dtype_that_holds_the_values(index):
    result = get_valid_numpy_dtype(index)
    assert isinstance(result, np.dtype)
    converted = np.empty(len(index), dtype=result)
    converted[:] = list(index)
    # Compatible means each value survives storage: expected = the original values.
    assert list(converted) == list(index)


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2000-01-01", periods=3, tz="US/Eastern"),
        pd.Index([1, None, 3], dtype="Int64"),
    ],
    ids=["tz_aware", "nullable_int"],
)
def test_extension_index_returns_numpy_dtype(index):
    result = get_valid_numpy_dtype(index)
    # Only the documented return type is checked: expected = an np.dtype instance.
    assert isinstance(result, np.dtype)


# NOT SETTLED: timezone-aware DatetimeIndex could map to datetime64 (dropping the zone) or object (keeping it); which should be returned?
# NOT SETTLED: CategoricalIndex could map to object or to the dtype of its categories; which should be returned?
