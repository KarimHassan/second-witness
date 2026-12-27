import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

import control
from control.ctrlplot import pole_zero_subplots


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def new_fig():
    return plt.figure(figsize=(8, 8), dpi=100)


def render_axes(nrows, ncols, **kwargs):
    """Return the rendered pixels inside each subplot, as a 2D list."""
    fig = new_fig()
    ax_array = pole_zero_subplots(nrows, ncols, fig=fig, **kwargs)
    for ax in ax_array.flat:
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba()).copy()
    height = image.shape[0]
    crops = []
    for row in ax_array:
        crops.append([])
        for ax in row:
            box = ax.get_window_extent()
            crops[-1].append(image[
                int(height - box.y1):int(height - box.y0),
                int(box.x0):int(box.x1)])
    return crops


def pixels_per_unit(ax):
    origin, unit_x, unit_y = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
    return unit_x[0] - origin[0], unit_y[1] - origin[1]


@pytest.mark.parametrize("nrows, ncols", [(1, 1), (1, 3), (3, 1), (2, 3)])
def test_returns_2d_array_of_distinct_axes(nrows, ncols):
    fig = new_fig()
    ax_array = pole_zero_subplots(nrows, ncols, fig=fig)
    assert isinstance(ax_array, np.ndarray)
    assert ax_array.shape == (nrows, ncols)
    assert all(isinstance(ax, Axes) for ax in ax_array.flat)
    assert all(ax.figure is fig for ax in ax_array.flat)
    # one distinct axes per cell: nrows * ncols of them
    assert len({id(ax) for ax in ax_array.flat}) == nrows * ncols


def test_array_indices_match_subplot_positions():
    ax_array = pole_zero_subplots(2, 3, fig=new_fig())
    for i in range(2):
        for j in range(3):
            spec = ax_array[i, j].get_subplotspec()
            assert spec.get_gridspec().get_geometry() == (2, 3)
            assert spec.rowspan.start == i
            assert spec.colspan.start == j


def test_figure_may_be_omitted():
    ax_array = pole_zero_subplots(2, 2)
    assert ax_array.shape == (2, 2)
    assert all(isinstance(ax, Axes) for ax in ax_array.flat)


@pytest.mark.parametrize("grid", [True, False, "empty"])
@pytest.mark.parametrize("dt", [0, True, 0.1])
def test_equal_scaling_gives_equal_units(grid, dt):
    fig = new_fig()
    ax = pole_zero_subplots(
        1, 1, grid=grid, dt=dt, scaling="equal", fig=fig)[0, 0]
    ax.set_xlim(-4, 4)
    ax.set_ylim(-1, 1)
    fig.canvas.draw()
    x_scale, y_scale = pixels_per_unit(ax)
    # equal scaling: (pixels per x unit) / (pixels per y unit) = 1
    np.testing.assert_allclose(x_scale / y_scale, 1.0, rtol=1e-6)


@pytest.mark.parametrize("grid", [True, False, "empty"])
def test_auto_scaling_leaves_aspect_free(grid):
    ax = pole_zero_subplots(
        1, 1, grid=grid, scaling="auto", fig=new_fig())[0, 0]
    assert ax.get_aspect() == "auto"


def test_second_call_with_changed_scaling():
    first = pole_zero_subplots(1, 1, scaling="auto", fig=new_fig())[0, 0]
    fig = new_fig()
    second = pole_zero_subplots(1, 1, scaling="equal", fig=fig)[0, 0]
    second.set_xlim(-4, 4)
    second.set_ylim(-1, 1)
    fig.canvas.draw()
    x_scale, y_scale = pixels_per_unit(second)
    assert first.get_aspect() == "auto"
    # equal scaling: ratio of pixels per unit = 1
    np.testing.assert_allclose(x_scale / y_scale, 1.0, rtol=1e-6)


def test_second_call_on_same_figure_with_changed_shape():
    fig = new_fig()
    pole_zero_subplots(1, 1, fig=fig)
    second = pole_zero_subplots(2, 3, fig=fig)
    assert second.shape == (2, 3)
    assert all(ax.figure is fig for ax in second.flat)
    for i in range(2):
        for j in range(3):
            spec = second[i, j].get_subplotspec()
            assert (spec.rowspan.start, spec.colspan.start) == (i, j)


@pytest.mark.parametrize("dt", [0, True])
def test_grid_true_differs_from_empty(dt):
    with_grid = render_axes(1, 1, grid=True, dt=dt)[0][0]
    empty = render_axes(1, 1, grid="empty", dt=dt)[0][0]
    assert not np.array_equal(with_grid, empty)


def test_continuous_and_discrete_grids_differ():
    continuous = render_axes(1, 1, grid=True, dt=0)[0][0]
    discrete = render_axes(1, 1, grid=True, dt=True)[0][0]
    assert not np.array_equal(continuous, discrete)


@pytest.mark.parametrize("nrows, ncols", [(1, 2), (2, 1)])
@pytest.mark.parametrize("styles", [[True, "empty"], ["empty", True]])
def test_grid_list_styles_each_subplot(nrows, ncols, styles):
    mixed = render_axes(nrows, ncols, grid=styles, dt=True)
    mixed = [crop for row in mixed for crop in row]
    for index, style in enumerate(styles):
        uniform = render_axes(nrows, ncols, grid=style, dt=True)
        uniform = [crop for row in uniform for crop in row]
        np.testing.assert_array_equal(mixed[index], uniform[index])


@pytest.mark.parametrize("timebases", [[0, True], [True, 0]])
def test_dt_list_sets_each_subplot_timebase(timebases):
    mixed = render_axes(1, 2, grid=True, dt=timebases)[0]
    for index, dt in enumerate(timebases):
        uniform = render_axes(1, 2, grid=True, dt=dt)[0]
        np.testing.assert_array_equal(mixed[index], uniform[index])


def test_rcparams_override_applies_and_can_change():
    for color in ["red", "blue"]:
        ax_array = pole_zero_subplots(
            1, 2, grid="empty", fig=new_fig(),
            rcParams={"axes.facecolor": color})
        for ax in ax_array.flat:
            assert to_rgba(ax.get_facecolor()) == to_rgba(color)


def test_rcparams_default_comes_from_config(monkeypatch):
    for color in ["green", "yellow"]:
        monkeypatch.setitem(
            control.config.defaults, "ctrlplot.rcParams",
            {"axes.facecolor": color})
        ax = pole_zero_subplots(1, 1, grid="empty", fig=new_fig())[0, 0]
        assert to_rgba(ax.get_facecolor()) == to_rgba(color)


# NOT SETTLED: "columns then rows" for a grid or dt list on a grid of 2x2 or larger: does the column index or the row index vary fastest?
# NOT SETTLED: how should grid=False differ from grid='empty', and what do grid=None and scaling=None resolve to?
