import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from control.ctrlplot import pole_zero_subplots


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def check_layout(axs, nrows, ncols, fig):
    assert isinstance(axs, np.ndarray)
    assert axs.shape == (nrows, ncols)  # nrows x ncols, always 2D
    assert len({id(ax) for ax in axs.flat}) == nrows * ncols  # all distinct
    for ax in axs.flat:
        assert isinstance(ax, matplotlib.axes.Axes)
        assert ax.figure is fig
        assert ax in fig.axes
    pos = [[axs[i, j].get_position(original=True) for j in range(ncols)]
           for i in range(nrows)]
    for i in range(nrows):
        for j in range(ncols - 1):
            assert pos[i][j].x0 < pos[i][j + 1].x0  # columns go left to right
            np.testing.assert_allclose(pos[i][j].y0, pos[i][j + 1].y0)
    for i in range(nrows - 1):
        for j in range(ncols):
            assert pos[i][j].y0 > pos[i + 1][j].y0  # rows go top to bottom
            np.testing.assert_allclose(pos[i][j].x0, pos[i + 1][j].x0)


def pixels_per_unit(ax):
    ax.figure.canvas.draw()
    p0 = ax.transData.transform((0.0, 0.0))
    p1 = ax.transData.transform((1.0, 1.0))
    return p1 - p0


@pytest.mark.parametrize("nrows, ncols", [(1, 1), (1, 3), (3, 1), (2, 3)])
@pytest.mark.parametrize("dt", [0, True])
@pytest.mark.parametrize("grid", [True, False, "empty"])
def test_returns_2d_array_of_axes_in_given_figure(nrows, ncols, dt, grid):
    fig = plt.figure()
    axs = pole_zero_subplots(nrows, ncols, grid=grid, dt=dt, fig=fig)
    check_layout(axs, nrows, ncols, fig)


def test_default_arguments_return_2d_array():
    axs = pole_zero_subplots(2, 2)
    assert isinstance(axs, np.ndarray)
    assert axs.shape == (2, 2)  # 2 rows x 2 columns
    for ax in axs.flat:
        assert isinstance(ax, matplotlib.axes.Axes)


@pytest.mark.parametrize("dt", [0, True, 0.1])
def test_empty_grid_draws_nothing(dt):
    fig = plt.figure()
    axs = pole_zero_subplots(1, 2, grid="empty", dt=dt, fig=fig)
    for ax in axs.flat:
        assert len(ax.lines) == 0
        assert len(ax.patches) == 0
        assert len(ax.texts) == 0


def test_true_grid_in_discrete_time_draws_grid():
    fig = plt.figure()
    axs = pole_zero_subplots(1, 1, grid=True, dt=True, fig=fig)
    assert len(axs[0, 0].lines) > 0


@pytest.mark.parametrize("nrows, ncols", [(1, 2), (2, 1)])
def test_grid_list_gives_each_subplot_its_style(nrows, ncols):
    fig = plt.figure()
    axs = pole_zero_subplots(
        nrows, ncols, grid=["empty", True], dt=True, fig=fig)
    first, second = axs.flat
    assert len(first.lines) == 0  # 'empty'
    assert len(second.lines) > 0  # True


@pytest.mark.parametrize("dt", [0, True])
def test_equal_scaling_gives_equal_units(dt):
    fig = plt.figure(figsize=(10, 4))
    axs = pole_zero_subplots(
        1, 2, grid="empty", dt=dt, fig=fig, scaling="equal")
    for ax in axs.flat:
        ax.plot([-3, 2], [-1, 1], "x")
        dx, dy = pixels_per_unit(ax)
        np.testing.assert_allclose(dx, dy, rtol=1e-6)  # 1 unit x = 1 unit y


def test_auto_scaling_gives_auto_aspect():
    fig = plt.figure()
    axs = pole_zero_subplots(2, 2, grid="empty", fig=fig, scaling="auto")
    for ax in axs.flat:
        assert ax.get_aspect() == "auto"


def test_rcparams_override_is_applied_on_each_call():
    for size in (23.0, 7.0):
        fig = plt.figure()
        axs = pole_zero_subplots(
            1, 2, grid="empty", fig=fig,
            rcParams={"axes.labelsize": size, "axes.titlesize": size})
        for ax in axs.flat:
            assert ax.xaxis.label.get_size() == size
            assert ax.yaxis.label.get_size() == size
            assert ax.title.get_size() == size


def test_second_call_with_new_grid():
    first = pole_zero_subplots(1, 1, grid=True, dt=True, fig=plt.figure())
    second = pole_zero_subplots(1, 1, grid="empty", dt=True, fig=plt.figure())
    assert len(first[0, 0].lines) > 0
    assert len(second[0, 0].lines) == 0


def test_second_call_with_new_shape():
    fig1, fig2 = plt.figure(), plt.figure()
    first = pole_zero_subplots(2, 3, grid="empty", fig=fig1)
    second = pole_zero_subplots(3, 2, grid="empty", fig=fig2)
    check_layout(first, 2, 3, fig1)
    check_layout(second, 3, 2, fig2)


# NOT SETTLED: a grid or dt list is ordered "columns then rows"; for a layout with several rows and columns, does the column index or the row index vary fastest?
