import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.text import Text

from sbi.analysis.plot import sbc_rank_plot


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def make_ranks(runs=200, params=1, num_posterior_samples=100, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.integers(0, num_posterior_samples + 1, size=(runs, params))
    return torch.as_tensor(values)


def axes_list(ax):
    return list(np.asarray(ax, dtype=object).ravel())


def all_text(fig):
    return " ".join(t.get_text() for t in fig.findobj(Text))


def line_ydata(ax):
    result = []
    for a in axes_list(ax):
        for line in a.get_lines():
            y = np.asarray(line.get_ydata(), dtype=float)
            y = y[np.isfinite(y)]
            if y.size > 2:
                result.append(y)
    return result


def drawn_colors(fig):
    found = []
    for a in fig.axes:
        for line in a.get_lines():
            found.append(to_rgb(line.get_color()))
        for patch in a.patches:
            found.append(tuple(patch.get_facecolor())[:3])
            found.append(tuple(patch.get_edgecolor())[:3])
        for collection in a.collections:
            for c in collection.get_facecolor():
                found.append(tuple(c)[:3])
            for c in collection.get_edgecolor():
                found.append(tuple(c)[:3])
    return found


def has_color(fig, color):
    return any(np.allclose(c, to_rgb(color), atol=1e-3) for c in drawn_colors(fig))


def bar_heights(ax):
    containers = [
        c for a in axes_list(ax) for c in a.containers if isinstance(c, BarContainer)
    ]
    assert len(containers) == 1
    return np.array([p.get_height() for p in containers[0]], dtype=float)


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_returns_figure_and_axes(plot_type):
    fig, ax = sbc_rank_plot(make_ranks(params=2), 100, plot_type=plot_type)
    assert isinstance(fig, Figure)
    assert all(isinstance(a, Axes) for a in axes_list(ax))
    assert all(a.figure is fig for a in axes_list(ax))


def test_accepts_numpy_input():
    fig, ax = sbc_rank_plot(make_ranks(params=2).numpy(), 100)
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_accepts_one_dimensional_ranks(plot_type):
    ranks = make_ranks()[:, 0]  # shape (200,), a single parameter
    fig, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type)
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_accepts_list_of_rank_sets(plot_type):
    ranks = [make_ranks(params=2, seed=0), make_ranks(params=2, seed=1)]
    fig, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type)
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_accepts_boundary_ranks(plot_type):
    ranks = torch.tensor([0, 100] * 100)  # both ends of [0, 100]
    fig, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type)
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("bad_rank", [-1, 101])  # outside [0, 100]
@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_rank_out_of_range_raises(bad_rank, plot_type):
    ranks = make_ranks()
    ranks[3, 0] = bad_rank
    with pytest.raises(ValueError):
        sbc_rank_plot(ranks, 100, plot_type=plot_type)


def test_rank_out_of_range_in_second_set_raises():
    bad = make_ranks(seed=1)
    bad[0, 0] = 101  # 101 > 100
    with pytest.raises(ValueError):
        sbc_rank_plot([make_ranks(), bad], 100)


def test_unknown_plot_type_raises():
    with pytest.raises(ValueError):
        sbc_rank_plot(make_ranks(), 100, plot_type="pdf")


def test_cdf_is_empirical_cdf_of_ranks():
    # 100 runs at rank 10 and 100 at rank 90: the ECDF steps 0 -> 100/200 = 0.5
    # -> 200/200 = 1.
    ranks = torch.tensor([10] * 100 + [90] * 100)
    fig, ax = sbc_rank_plot(ranks, 100, plot_type="cdf", num_bins=10)

    def matches(y):
        only_levels = all(np.isclose(v, [0.0, 0.5, 1.0]).any() for v in y)
        return (
            only_levels
            and np.isclose(y, 0.5).any()
            and np.isclose(y[-1], 1.0)
            and np.all(np.diff(y) >= -1e-9)
        )

    assert any(matches(y) for y in line_ydata(ax))


def test_cdf_diff_shows_large_deviation_for_extreme_ranks():
    # All ranks equal 100: the ECDF stays 0 until the last of 10 bins, where the
    # uniform CDF has reached about 9/10 = 0.9, so |difference| is about 0.9.
    ranks = torch.full((200,), 100)
    fig, ax = sbc_rank_plot(ranks, 100, plot_type="cdf-diff", num_bins=10)
    assert any(0.8 < np.abs(y).max() <= 1.0 + 1e-9 for y in line_ydata(ax))


def test_hist_bar_heights_follow_rank_counts():
    # 10, 20, 30, 40 runs fall in the four quarters of [0, 100]. As fractions of
    # the 100 runs: 0.1, 0.2, 0.3, 0.4 (independent of count/density scaling).
    ranks = torch.tensor([5] * 10 + [35] * 20 + [65] * 30 + [95] * 40)
    fig, ax = sbc_rank_plot(ranks, 100, plot_type="hist", num_bins=4)
    heights = bar_heights(ax)
    assert len(heights) == 4
    np.testing.assert_allclose(heights / heights.sum(), [0.1, 0.2, 0.3, 0.4])


def test_hist_default_number_of_bins():
    fig, ax = sbc_rank_plot(make_ranks(runs=200), 100, plot_type="hist")
    assert len(bar_heights(ax)) == 10  # 200 runs / 20 = 10


def test_hist_single_set_is_firebrick():
    fig, ax = sbc_rank_plot(make_ranks(), 100, plot_type="hist")
    assert has_color(fig, "firebrick")


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff"])
def test_colors_per_parameter_for_single_set(plot_type):
    colors = ["#123456", "#abcdef"]
    fig, ax = sbc_rank_plot(
        make_ranks(params=2), 100, plot_type=plot_type, colors=colors
    )
    assert all(has_color(fig, c) for c in colors)


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_colors_per_rank_set(plot_type):
    colors = ["#123456", "#abcdef"]
    ranks = [make_ranks(params=2, seed=0), make_ranks(params=2, seed=1)]
    fig, ax = sbc_rank_plot(ranks, 100, plot_type=plot_type, colors=colors)
    assert all(has_color(fig, c) for c in colors)


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_parameter_labels_appear(plot_type):
    fig, ax = sbc_rank_plot(
        make_ranks(params=2),
        100,
        plot_type=plot_type,
        parameter_labels=["alpha_param", "beta_param"],
    )
    text = all_text(fig)
    assert "alpha_param" in text
    assert "beta_param" in text


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff", "hist"])
def test_ranks_labels_appear(plot_type):
    ranks = [make_ranks(params=2, seed=0), make_ranks(params=2, seed=1)]
    fig, ax = sbc_rank_plot(
        ranks, 100, plot_type=plot_type, ranks_labels=["method_one", "method_two"]
    )
    text = all_text(fig)
    assert "method_one" in text
    assert "method_two" in text


def test_default_figsize_single_parameter_cdf():
    fig, ax = sbc_rank_plot(make_ranks(), 100, plot_type="cdf")
    np.testing.assert_allclose(fig.get_size_inches(), (8, 5))  # documented default


def test_custom_figsize():
    fig, ax = sbc_rank_plot(make_ranks(), 100, figsize=(6, 3))
    np.testing.assert_allclose(fig.get_size_inches(), (6, 3))  # as passed


def test_plots_in_given_axes_and_uses_its_figure():
    given_fig, given_ax = plt.subplots()
    fig, ax = sbc_rank_plot(make_ranks(), 100, ax=given_ax)
    assert fig is given_fig
    assert axes_list(ax)[0] is given_ax
    assert len(given_ax.get_lines()) > 0


def test_hist_plots_in_given_axes_array():
    given_fig, given_axes = plt.subplots(1, 2)
    fig, ax = sbc_rank_plot(
        make_ranks(params=2), 100, plot_type="hist", ax=given_axes
    )
    assert fig is given_fig
    assert all(a in axes_list(ax) for a in given_axes)
    assert any(a.has_data() for a in given_axes)


# LOOKS WRONG: default figsize is stated as (len(ranks) * 4, 5), I would expect a width based on the number of subplots or parameters, because for a single tensor len(ranks) is num_sbc_runs, and no condition says when this applies instead of (8, 5).
# NOT SETTLED: the sign of "cdf-diff" is not stated; is it the empirical CDF minus the uniform CDF, or the reverse?
