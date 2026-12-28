import numpy as np
import pandas as pd
import pytest

from xarray.core.utils import get_valid_numpy_dtype

NUMPY_DTYPES = [
    "bool",
    "int8",
    "int32",
    "int64",
    "uint8",
    "uint64",
    "float32",
    "float64",
    "complex128",
    "datetime64[ns]",
    "timedelta64[ns]",
    "object",
    "U3",
    "S3",
]


@pytest.mark.parametrize("dtype", NUMPY_DTYPES)
def test_numpy_array_keeps_its_numpy_dtype(dtype):
    array = np.zeros(3, dtype=dtype)
    result = get_valid_numpy_dtype(array)
    assert isinstance(result, np.dtype)
    # expected: the array's dtype is already a numpy dtype, so it is unchanged
    assert result == np.dtype(dtype)


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([1, 2, 3], dtype="int64"),
        pd.Index([1, 2, 3], dtype="int32"),
        pd.Index([1, 2, 3], dtype="uint64"),
        pd.Index([1.5, 2.5], dtype="float32"),
        pd.Index([1.5, np.nan], dtype="float64"),
        pd.Index(["a", "b"], dtype=object),
        pd.Index([1, "a", 2.5], dtype=object),
        pd.RangeIndex(5),
        pd.date_range("2000-01-01", periods=3),
        pd.timedelta_range("1 day", periods=3),
    ],
    ids=lambda index: f"{type(index).__name__}-{index.dtype}",
)
def test_index_with_numpy_dtype_keeps_that_dtype(index):
    result = get_valid_numpy_dtype(index)
    assert isinstance(result, np.dtype)
    # expected: index.dtype is itself a numpy dtype, so it is unchanged
    assert result == index.dtype


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(["a", "b"]),
        pd.CategoricalIndex(["a", "b", "a"]),
        pd.CategoricalIndex([1, 2, 1]),
        pd.CategoricalIndex(["a", None, "b"]),
        pd.CategoricalIndex([1, None, 2]),
        pd.date_range("2000-01-01", periods=3, tz="US/Eastern"),
        pd.period_range("2000-01", periods=3, freq="M"),
        pd.interval_range(start=0, end=3),
        pd.Index([1, 2, 3], dtype="Int64"),
        pd.Index([1, None, 3], dtype="Int64"),
        pd.Index([True, None], dtype="boolean"),
        pd.Index(["a", None], dtype="string"),
    ],
    ids=lambda index: f"{type(index).__name__}-{index.dtype}-{index.hasnans}",
)
def test_pandas_index_yields_numpy_dtype_that_can_hold_its_values(index):
    result = get_valid_numpy_dtype(index)
    # expected: a numpy dtype, never a pandas extension dtype
    assert isinstance(result, np.dtype)
    # wrapping the index requires its values to be convertible to that dtype
    values = np.asarray(index, dtype=result)
    # one element per index entry
    assert values.shape == (len(index),)


def test_multiindex_yields_object_compatible_dtype():
    index = pd.MultiIndex.from_product([["a", "b"], [1, 2]])
    result = get_valid_numpy_dtype(index)
    # each entry is a tuple mixing str and int; only object can hold it
    assert result == np.dtype(object)


def test_input_is_not_modified():
    index = pd.CategoricalIndex(["a", "b", "a"])
    original = index.copy()
    get_valid_numpy_dtype(index)
    assert index.dtype == original.dtype
    assert index.equals(original)


# NOT SETTLED: the dtype for pandas extension dtypes (categorical, tz-aware datetime, nullable, string) is not stated; should each become object, or the closest numpy dtype such as the categories' dtype or datetime64 in UTC?
