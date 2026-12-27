import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest

from control.ctrlplot import pole_zero_subplots


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def signature(ax):
    """Summarize what has been drawn on an axes, for comparing grid styles."""
    ax.figure.canvas.draw()
    return (
        type(ax).__name__,
        len(ax.lines),
        len(ax.patches),
        len(ax.texts),
        len(ax.collections),
    )


@pytest.mark.parametrize("grid", [True, False, "empty"])
@pytest.mark.parametrize("nrows, ncols", [(1, 1), (1, 3), (3, 1), (2, 3)])
def test_returns_2d_array_of_axes(nrows, ncols, grid):
    ax_array = pole_zero_subplots(nrows, ncols, grid=grid, fig=plt.figure())

    assert isinstance(ax_array, np.ndarray)
    assert ax_array.ndim == 2  # documented as a 2D array, even for 1x1
    assert ax_array.shape == (nrows, ncols)  # rows by columns
    assert all(isinstance(ax, matplotlib.axes.Axes) for ax in ax_array.flat)


def test_every_entry_is_a_distinct_axes():
    ax_array = pole_zero_subplots(2, 3, fig=plt.figure())

    assert len({id(ax) for ax in ax_array.flat}) == 6  # 2 * 3 = 6


def test_array_indices_match_layout_on_figure():
    ax_array = pole_zero_subplots(2, 3, grid="empty", fig=plt.figure())
    pos = [[ax.get_position(original=True) for ax in row] for row in ax_array]

    for row in range(2):
        # column index increases from left to right
        assert pos[row][0].x0 < pos[row][1].x0 < pos[row][2].x0
    for col in range(3):
        # row 0 is above row 1
        assert pos[0][col].y0 > pos[1][col].y0


@pytest.mark.parametrize("grid", [True, False, "empty"])
def test_uses_given_figure(grid):
    fig = plt.figure()
    other = plt.figure()  # make a different figure the current one

    ax_array = pole_zero_subplots(2, 2, grid=grid, fig=fig)

    for ax in ax_array.flat:
        assert ax.figure is fig
        assert ax in fig.axes
    assert len(other.axes) == 0


def test_without_figure_all_axes_share_one_figure():
    ax_array = pole_zero_subplots(2, 2)

    assert all(ax.figure is ax_array[0, 0].figure for ax in ax_array.flat)


@pytest.mark.parametrize("grid", [True, False, "empty"])
def test_equal_scaling(grid):
    ax_array = pole_zero_subplots(
        1, 2, grid=grid, scaling="equal", fig=plt.figure())

    for ax in ax_array.flat:
        # equal scaling: one y unit / one x unit = 1 / 1 = 1.0
        assert ax.get_aspect() == 1.0


@pytest.mark.parametrize("grid", [True, False, "empty"])
def test_auto_scaling(grid):
    ax_array = pole_zero_subplots(
        1, 2, grid=grid, scaling="auto", fig=plt.figure())

    for ax in ax_array.flat:
        assert ax.get_aspect() == "auto"


@pytest.mark.parametrize("dt", [0, True])
def test_grid_list_sets_style_of_each_subplot(dt):
    # A single row, so the order of the list is unambiguous
    styles = [True, False, "empty"]
    expected = [
        signature(pole_zero_subplots(
            1, 1, grid=style, dt=dt, fig=plt.figure())[0, 0])
        for style in styles
    ]

    ax_array = pole_zero_subplots(1, 3, grid=styles, dt=dt, fig=plt.figure())

    assert [signature(ax) for ax in ax_array[0]] == expected


def test_dt_list_sets_timebase_of_each_subplot():
    # dt=0 is continuous time, dt=True is discrete time
    timebases = [0, True]
    expected = [
        signature(pole_zero_subplots(
            1, 1, grid=True, dt=dt, fig=plt.figure())[0, 0])
        for dt in timebases
    ]

    ax_array = pole_zero_subplots(
        1, 2, grid=True, dt=timebases, fig=plt.figure())

    assert [signature(ax) for ax in ax_array[0]] == expected


@pytest.mark.parametrize("grid", [True, False, "empty"])
def test_rcparams_override_is_applied(grid):
    ax_array = pole_zero_subplots(
        1, 2, grid=grid, fig=plt.figure(),
        rcParams={"axes.facecolor": "red"})

    for ax in ax_array.flat:
        # "red" as RGBA = (1, 0, 0, 1)
        assert mcolors.to_rgba(ax.get_facecolor()) == (1.0, 0.0, 0.0, 1.0)


# NOT SETTLED: "columns then rows" for a list of grid styles (or timebases) in a multi-row, multi-column layout: does the list fill across the columns of each row first (row-major), or down each column first?
# NOT SETTLED: the behaviour when grid, dt or scaling is left as None: which grid style, timebase and scaling should apply, and do configuration defaults control them?
