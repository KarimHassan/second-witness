import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

from control.ctrlplot import pole_zero_subplots


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


SHAPES = [(1, 1), (1, 3), (3, 1), (2, 3)]


@pytest.mark.parametrize("nrows, ncols", SHAPES)
def test_returns_2d_array_of_requested_shape(nrows, ncols):
    ax_array = pole_zero_subplots(nrows, ncols, fig=plt.figure())
    assert isinstance(ax_array, np.ndarray)
    assert ax_array.ndim == 2  # documented as a 2D array, even for 1x1
    assert ax_array.shape == (nrows, ncols)  # (rows, columns)
    assert all(isinstance(ax, Axes) for ax in ax_array.flat)


@pytest.mark.parametrize("nrows, ncols", SHAPES)
def test_axes_are_distinct_and_belong_to_given_figure(nrows, ncols):
    fig = plt.figure()
    ax_array = pole_zero_subplots(nrows, ncols, fig=fig)
    assert len({id(ax) for ax in ax_array.flat}) == nrows * ncols  # one each
    assert all(ax.figure is fig for ax in ax_array.flat)
    assert all(ax in fig.axes for ax in ax_array.flat)


def test_given_figure_used_even_when_not_current():
    target = plt.figure()
    other = plt.figure()  # now the current figure
    ax_array = pole_zero_subplots(2, 2, fig=target)
    assert all(ax.figure is target for ax in ax_array.flat)
    assert len(other.axes) == 0  # nothing was requested on this figure


def test_array_indices_match_subplot_layout():
    ax_array = pole_zero_subplots(2, 3, grid=False, fig=plt.figure())
    boxes = [[ax.get_position(original=True) for ax in row]
             for row in ax_array]
    for i in range(2):
        for j in range(2):  # column j is left of column j+1
            assert boxes[i][j].x0 < boxes[i][j + 1].x0
    for j in range(3):  # row 0 is above row 1
        assert boxes[0][j].y0 > boxes[1][j].y0


def test_creates_axes_when_no_figure_given():
    ax_array = pole_zero_subplots(2, 2)
    assert ax_array.shape == (2, 2)  # 2 rows, 2 columns
    assert all(ax.figure is not None for ax in ax_array.flat)


@pytest.mark.parametrize("grid", [True, False, "empty"])
@pytest.mark.parametrize("dt", [0, 0.1, True])
def test_every_grid_style_and_timebase_returns_axes(grid, dt):
    fig = plt.figure()
    ax_array = pole_zero_subplots(2, 2, grid=grid, dt=dt, fig=fig)
    assert ax_array.shape == (2, 2)  # 2 rows, 2 columns
    assert all(ax.figure is fig for ax in ax_array.flat)


def test_accepts_list_of_grid_styles_and_timebases():
    fig = plt.figure()
    ax_array = pole_zero_subplots(
        2, 2, grid=[True, False, "empty", True], dt=[0, 0.1, 0, True],
        fig=fig)
    assert ax_array.shape == (2, 2)  # 4 list entries = 2 * 2 subplots
    assert all(ax.figure is fig for ax in ax_array.flat)


@pytest.mark.parametrize("grid", [False, "empty"])
def test_equal_scaling_sets_equal_aspect(grid):
    ax_array = pole_zero_subplots(
        2, 2, grid=grid, scaling="equal", fig=plt.figure())
    # 'equal' means one y data unit per x data unit: aspect = 1/1 = 1
    assert all(ax.get_aspect() in ("equal", 1.0) for ax in ax_array.flat)


@pytest.mark.parametrize("grid", [False, "empty"])
def test_auto_scaling_sets_auto_aspect(grid):
    ax_array = pole_zero_subplots(
        2, 2, grid=grid, scaling="auto", fig=plt.figure())
    assert all(ax.get_aspect() == "auto" for ax in ax_array.flat)


def test_rcparams_override_is_applied_to_axes():
    ax_array = pole_zero_subplots(
        1, 2, grid=False, fig=plt.figure(),
        rcParams={"axes.facecolor": "red"})
    # red = RGBA (1, 0, 0, 1)
    assert all(ax.get_facecolor() == to_rgba("red") for ax in ax_array.flat)

# NOT SETTLED: the order of list-valued `grid` and `dt` ("columns then rows") could be read as row-major or column-major; does entry 1 go to subplot [0, 1] or [1, 0]?
# NOT SETTLED: the effect of `scaling=None` is not described; does it take a configured default, depend on the grid style, or leave Matplotlib's aspect unchanged?
