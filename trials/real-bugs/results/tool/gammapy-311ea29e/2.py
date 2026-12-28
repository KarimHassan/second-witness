import numpy as np
import pytest
from astropy.table import Table

from gammapy.maps.axes import LabelMapAxis

# Tables follow the GADF serialization convention: the header key AXCOLS<n>
# (n counted from 1) names the column of axis n, so idx=0 maps to AXCOLS1.
# Labels are given unique and in alphabetical order, so that the expected
# result does not depend on any sorting or de-duplication rule.


def make_table(labels, colname="DATASET", key="AXCOLS1"):
    table = Table()
    table[colname] = labels
    table.meta[key] = colname
    return table


def test_from_table_returns_label_map_axis():
    table = make_table(["alpha", "beta", "gamma"])
    axis = LabelMapAxis.from_table(table)
    assert isinstance(axis, LabelMapAxis)


def test_from_table_number_of_bins():
    table = make_table(["alpha", "beta", "gamma"])
    axis = LabelMapAxis.from_table(table)
    assert axis.nbin == 3  # three rows, one label each


def test_from_table_labels():
    table = make_table(["alpha", "beta", "gamma"])
    axis = LabelMapAxis.from_table(table)
    # the centers of a label axis are its labels, taken from the column
    np.testing.assert_array_equal(axis.center, ["alpha", "beta", "gamma"])


def test_from_table_name():
    table = make_table(["alpha", "beta"])
    axis = LabelMapAxis.from_table(table)
    # the name comes from column "DATASET"; letter case is not specified
    assert axis.name.lower() == "dataset"


def test_from_table_single_label():
    table = make_table(["only"])
    axis = LabelMapAxis.from_table(table)
    assert axis.nbin == 1  # one row
    np.testing.assert_array_equal(axis.center, ["only"])


def test_from_table_labels_of_different_length():
    table = make_table(["a", "bbbbbbbbbbbb", "cc"])
    axis = LabelMapAxis.from_table(table)
    # no label may be truncated
    np.testing.assert_array_equal(axis.center, ["a", "bbbbbbbbbbbb", "cc"])


def test_from_table_explicit_format_and_idx():
    table = make_table(["alpha", "beta"])
    axis = LabelMapAxis.from_table(table, format="gadf", idx=0)
    assert axis.nbin == 2  # two rows
    np.testing.assert_array_equal(axis.center, ["alpha", "beta"])


def test_from_table_second_axis_selected_by_idx():
    table = Table()
    table["FIRST"] = ["a", "b"]
    table["SECOND"] = ["c", "d"]
    table.meta["AXCOLS1"] = "FIRST"
    table.meta["AXCOLS2"] = "SECOND"

    axis = LabelMapAxis.from_table(table, idx=1)

    # idx=1 is the second axis, described by AXCOLS2
    assert axis.name.lower() == "second"
    np.testing.assert_array_equal(axis.center, ["c", "d"])


def test_from_table_default_idx_is_first_axis():
    table = Table()
    table["FIRST"] = ["a", "b"]
    table["SECOND"] = ["c", "d"]
    table.meta["AXCOLS1"] = "FIRST"
    table.meta["AXCOLS2"] = "SECOND"

    axis = LabelMapAxis.from_table(table)

    # default idx=0 is the first axis, described by AXCOLS1
    assert axis.name.lower() == "first"
    np.testing.assert_array_equal(axis.center, ["a", "b"])


def test_from_table_ignores_unrelated_columns():
    table = make_table(["alpha", "beta"])
    table["OTHER"] = [1.0, 2.0]
    axis = LabelMapAxis.from_table(table)
    assert axis.nbin == 2  # two rows; the extra column adds no bins
    np.testing.assert_array_equal(axis.center, ["alpha", "beta"])


def test_from_table_labels_map_to_indices():
    table = make_table(["alpha", "beta", "gamma"])
    axis = LabelMapAxis.from_table(table)
    idx = axis.coord_to_idx(np.array(["gamma", "alpha"]))
    # zero-based positions: gamma -> 2, alpha -> 0
    np.testing.assert_array_equal(np.ravel(idx), [2, 0])


# LOOKS WRONG: `from_table` of `LabelMapAxis` says it creates and returns a `TimeMapAxis` ("time map axis"), I would expect a `LabelMapAxis`, since it is a classmethod of the label axis.
# LOOKS WRONG: `table` is typed as `~astropy.table.Table` but described as "Bin table HDU", I would expect "table", since an HDU is a different FITS object.
# NOT SETTLED: the table layout is not described; which header key and column hold the labels for a given `idx`, and how is the axis name (including letter case) derived from them?
# NOT SETTLED: the label column may be unsorted or contain repeated values; should row order and duplicates be preserved, or should the labels be sorted and made unique?
