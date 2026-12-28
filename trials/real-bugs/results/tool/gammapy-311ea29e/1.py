import numpy as np
import pytest
from astropy.table import Table

from gammapy.maps.axes import LabelMapAxis

# Labels are unique and already in alphabetical order, so the expected result
# does not depend on whether the method sorts them.
LABELS = ["crab", "mrk421", "vela"]


def make_table(labels, name="dataset", idx=0):
    """Build a GADF table whose AXCOLS<idx+1> keyword names the label column."""
    header = LabelMapAxis(labels=labels, name=name).to_header(format="gadf", idx=idx)
    # GADF: AXCOLSn (n counted from 1) holds the column name of axis n
    colname = header[f"AXCOLS{idx + 1}"]
    table = Table()
    table[colname] = labels
    table.meta.update(dict(header))
    return table


def test_from_table_returns_label_map_axis():
    axis = LabelMapAxis.from_table(make_table(LABELS), format="gadf", idx=0)

    assert isinstance(axis, LabelMapAxis)


def test_from_table_labels():
    axis = LabelMapAxis.from_table(make_table(LABELS))

    # one label per table row, in row order: crab, mrk421, vela
    assert list(axis.center) == ["crab", "mrk421", "vela"]


def test_from_table_nbin():
    axis = LabelMapAxis.from_table(make_table(LABELS))

    # 3 distinct labels -> 3 bins
    assert axis.nbin == 3


def test_from_table_name_round_trip():
    axis = LabelMapAxis.from_table(make_table(LABELS, name="dataset"))

    # the name written by to_header is recovered: "dataset"
    assert axis.name == "dataset"


def test_from_table_label_indices():
    axis = LabelMapAxis.from_table(make_table(LABELS))
    idx = axis.coord_to_idx(np.array(["vela", "crab", "mrk421"]))

    # positions in [crab, mrk421, vela]: vela=2, crab=0, mrk421=1
    np.testing.assert_array_equal(np.squeeze(idx), [2, 0, 1])


def test_from_table_single_label():
    axis = LabelMapAxis.from_table(make_table(["crab"]))

    # 1 row -> 1 bin
    assert axis.nbin == 1
    assert list(axis.center) == ["crab"]


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_from_table_axis_index(idx):
    table = make_table(LABELS, name="dataset", idx=idx)
    axis = LabelMapAxis.from_table(table, format="gadf", idx=idx)

    # idx selects keyword AXCOLS<idx+1>: AXCOLS1, AXCOLS2 or AXCOLS3
    assert axis.name == "dataset"
    assert list(axis.center) == ["crab", "mrk421", "vela"]


@pytest.mark.parametrize(
    "idx, name, labels",
    [
        (0, "dataset", ["crab", "mrk421", "vela"]),  # AXCOLS1
        (1, "model", ["gauss", "point", "shell"]),  # AXCOLS2
    ],
)
def test_from_table_selects_requested_axis(idx, name, labels):
    table = make_table(["crab", "mrk421", "vela"], name="dataset", idx=0)
    other = make_table(["gauss", "point", "shell"], name="model", idx=1)
    for colname in other.colnames:
        table[colname] = other[colname]
    table.meta.update(other.meta)

    axis = LabelMapAxis.from_table(table, idx=idx)

    assert axis.name == name
    assert list(axis.center) == labels


def test_from_table_does_not_modify_table():
    table = make_table(LABELS)
    colnames = list(table.colnames)
    meta = dict(table.meta)

    LabelMapAxis.from_table(table)

    assert table.colnames == colnames
    assert dict(table.meta) == meta
    # the single column still holds the 3 input rows
    assert list(table[colnames[0]]) == ["crab", "mrk421", "vela"]


# LOOKS WRONG: the summary says "Create time map axis from table", I would expect "label map axis", because the method belongs to LabelMapAxis.
# LOOKS WRONG: the return type is given as `TimeMapAxis` ("Time map axis"), I would expect `LabelMapAxis`, because this is a classmethod of LabelMapAxis.
# LOOKS WRONG: `table` is typed as `~astropy.table.Table` but described as "Bin table HDU", I would expect "table", because an astropy Table is not a FITS HDU.
# NOT SETTLED: rows with repeated or unsorted labels could be kept as they are, deduplicated in first-seen order or sorted; which labels and order should the axis have?
