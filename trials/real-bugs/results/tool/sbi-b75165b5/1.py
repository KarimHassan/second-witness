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


def uniform_ranks(num_runs=200, num_params=1, num_posterior_samples=99):
    rng = np.random.default_rng(0)
    return rng.integers(0, num_posterior_samples + 1, size=(num_runs, num_params))


def bar_containers(fig):
    return [c for a in fig.axes for c in a.containers if isinstance(c, BarContainer)]


def heights(container):
    return np.array([p.get_height() for p in container.patches], dtype=float)


def line_ydata(fig):
    return [
        np.asarray(line.get_ydata(), dtype=float)
        for a in fig.axes
        for line in a.get_lines()
    ]


def line_colors(fig):
    return [to_rgb(line.get_color()) for a in fig.axes for line in a.get_lines()]


def all_text(fig):
    return " ".join(t.get_text() for t in fig.findobj(Text))


@pytest.mark.parametrize("plot_type", ["hist", "cdf", "cdf-diff"])
def test_returns_figure_and_axes(plot_type):
    fig, ax = sbc_rank_plot(
        torch.as_tensor(uniform_ranks(num_params=2)), 99, plot_type=plot_type
    )
    assert isinstance(fig, Figure)
    axes = np.ravel(np.asarray(ax, dtype=object))
    assert axes.size >= 1
    assert all(isinstance(a, Axes) and a.figure is fig for a in axes)


@pytest.mark.parametrize("plot_type", ["hist", "cdf", "cdf-diff"])
def test_boundary_ranks_are_accepted(plot_type):
    # Valid range is the closed interval [0, 9].
    ranks = np.array([0, 9] * 50)
    fig, _ = sbc_rank_plot(ranks, 9, num_bins=5, plot_type=plot_type)
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("bad_rank", [-1, 10])
@pytest.mark.parametrize("plot_type", ["hist", "cdf", "cdf-diff"])
def test_rank_outside_range_raises(bad_rank, plot_type):
    ranks = np.array([1, 2, 3, bad_rank] * 10)  # -1 < 0 and 10 > 9
    with pytest.raises(ValueError):
        sbc_rank_plot(ranks, 9, num_bins=5, plot_type=plot_type)


def test_rank_outside_range_in_second_set_raises():
    good = np.array([1, 2, 3, 4] * 10)
    bad = np.array([1, 2, 3, 10] * 10)  # 10 > 9
    with pytest.raises(ValueError):
        sbc_rank_plot([good, bad], 9, num_bins=5)


def test_unknown_plot_type_raises():
    with pytest.raises(ValueError):
        sbc_rank_plot(uniform_ranks(), 99, plot_type="pdf")


def test_hist_has_requested_number_of_bins():
    fig, _ = sbc_rank_plot(uniform_ranks(), 99, num_bins=7, plot_type="hist")
    containers = bar_containers(fig)
    assert len(containers) == 1
    assert len(containers[0].patches) == 7  # num_bins = 7


def test_hist_default_number_of_bins():
    fig, _ = sbc_rank_plot(uniform_ranks(num_runs=200), 99, plot_type="hist")
    containers = bar_containers(fig)
    assert len(containers) == 1
    assert len(containers[0].patches) == 10  # 200 runs / 20 = 10


@pytest.mark.parametrize("as_input", [np.asarray, torch.as_tensor])
def test_hist_bar_proportions(as_input):
    ranks = as_input(np.array([0] * 30 + [9] * 10))
    fig, _ = sbc_rank_plot(ranks, 9, num_bins=2, plot_type="hist")
    h = heights(bar_containers(fig)[0])
    # low bin 30/40 = 0.75, high bin 10/40 = 0.25 (counts or density)
    np.testing.assert_allclose(h / h.sum(), [0.75, 0.25])


def test_hist_each_parameter_uses_its_own_column():
    first = np.array([0] * 30 + [9] * 10)
    second = np.array([0] * 8 + [9] * 32)
    fig, _ = sbc_rank_plot(
        np.stack([first, second], axis=1), 9, num_bins=2, plot_type="hist"
    )
    # first: 30/40 = 0.75 low; second: 8/40 = 0.2 low
    low = sorted(heights(c)[0] / heights(c).sum() for c in bar_containers(fig))
    np.testing.assert_allclose(low, [0.2, 0.75])


def test_hist_single_set_is_firebrick():
    fig, _ = sbc_rank_plot(uniform_ranks(), 99, plot_type="hist")
    for patch in bar_containers(fig)[0].patches:
        np.testing.assert_allclose(patch.get_facecolor()[:3], to_rgb("firebrick"))


def test_hist_uses_given_color():
    fig, _ = sbc_rank_plot(uniform_ranks(), 99, plot_type="hist", colors=["green"])
    for patch in bar_containers(fig)[0].patches:
        np.testing.assert_allclose(patch.get_facecolor()[:3], to_rgb("green"))


def test_cdf_all_ranks_zero():
    fig, _ = sbc_rank_plot(np.zeros(100, dtype=int), 9, num_bins=10)
    # every rank is in the first bin, so the CDF is 100/100 = 1 from there on
    assert any(len(y) > 2 and np.allclose(y[1:], 1.0) for y in line_ydata(fig))


def test_cdf_all_ranks_maximal():
    fig, _ = sbc_rank_plot(np.full(100, 9), 9, num_bins=10)
    # CDF is 0/100 below the last bin and 100/100 = 1 at the end
    assert any(
        np.isclose(y.min(), 0.0)
        and np.isclose(y[-1], 1.0)
        and np.mean(np.isclose(y, 0.0)) >= 0.5
        for y in line_ydata(fig)
    )


@pytest.mark.parametrize(
    "plot_type, default_bins",
    [("cdf", 20), ("cdf-diff", 20)],  # 200 runs / 10 = 20
)
def test_cdf_default_number_of_bins(plot_type, default_bins):
    ranks = uniform_ranks(num_runs=200)
    np.random.seed(0)
    fig_default, _ = sbc_rank_plot(ranks, 99, plot_type=plot_type)
    np.random.seed(0)
    fig_explicit, _ = sbc_rank_plot(
        ranks, 99, num_bins=default_bins, plot_type=plot_type
    )
    default_lines = line_ydata(fig_default)
    explicit_lines = line_ydata(fig_explicit)
    assert len(default_lines) == len(explicit_lines) > 0
    for a, b in zip(default_lines, explicit_lines):
        np.testing.assert_allclose(a, b)


def test_cdf_diff_shows_large_deviation_from_uniformity():
    fig, _ = sbc_rank_plot(
        np.zeros(100, dtype=int), 9, num_bins=10, plot_type="cdf-diff"
    )
    # first bin: ECDF = 1, uniform CDF = 1/10, so |difference| = 0.9;
    # allow one bin of offset in the reference: 1 - 2/10 = 0.8
    assert any(np.max(np.abs(y)) >= 0.8 - 1e-9 for y in line_ydata(fig))


@pytest.mark.parametrize("plot_type", ["cdf", "cdf-diff"])
def test_colors_per_ranks_set(plot_type):
    sets = [uniform_ranks(), uniform_ranks()]
    fig, _ = sbc_rank_plot(
        sets, 99, plot_type=plot_type, colors=["magenta", "green"]
    )
    used = line_colors(fig)
    assert to_rgb("magenta") in used
    assert to_rgb("green") in used


def test_colors_per_parameter_for_single_set():
    fig, _ = sbc_rank_plot(
        uniform_ranks(num_params=2), 99, colors=["magenta", "green"]
    )
    used = line_colors(fig)
    assert to_rgb("magenta") in used
    assert to_rgb("green") in used


@pytest.mark.parametrize("plot_type", ["hist", "cdf", "cdf-diff"])
def test_parameter_labels_are_shown(plot_type):
    fig, _ = sbc_rank_plot(
        uniform_ranks(num_params=2),
        99,
        plot_type=plot_type,
        parameter_labels=["alpha_param", "beta_param"],
    )
    text = all_text(fig)
    assert "alpha_param" in text
    assert "beta_param" in text


def test_ranks_labels_are_shown():
    sets = [torch.as_tensor(uniform_ranks()), torch.as_tensor(uniform_ranks())]
    fig, _ = sbc_rank_plot(sets, 99, ranks_labels=["method_one", "method_two"])
    text = all_text(fig)
    assert "method_one" in text
    assert "method_two" in text


def test_one_dimensional_ranks_match_single_column():
    ranks = uniform_ranks()
    fig_1d, _ = sbc_rank_plot(ranks[:, 0], 99, num_bins=8, plot_type="hist")
    fig_2d, _ = sbc_rank_plot(ranks, 99, num_bins=8, plot_type="hist")
    np.testing.assert_allclose(
        heights(bar_containers(fig_1d)[0]), heights(bar_containers(fig_2d)[0])
    )


def test_plots_in_given_axes_and_infers_figure():
    given_fig, given_ax = plt.subplots()
    fig, ax = sbc_rank_plot(uniform_ranks(), 99, ax=given_ax)
    assert fig is given_fig
    assert np.ravel(np.asarray(ax, dtype=object))[0] is given_ax
    assert len(given_ax.get_lines()) >= 1


def test_explicit_figsize():
    fig, _ = sbc_rank_plot(uniform_ranks(), 99, figsize=(7, 3))
    np.testing.assert_allclose(fig.get_size_inches(), (7, 3))


# LOOKS WRONG: default figsize is "(8, 5) or (len(ranks) * 4, 5)", I would expect a width based on the number of subplots, since len(ranks) of a single tensor is num_sbc_runs, and no condition says which default applies.
# LOOKS WRONG: default num_bins is num_sbc_runs / 10 or / 20, I would expect integer rounding with a minimum of at least 1, since 10 runs give 0.5 histogram bins.

# NOT SETTLED: the sign and reference of "cdf-diff"; is it empirical minus uniform, and is uniformity evaluated at each bin's left or right edge?
# NOT SETTLED: the default bin count when num_sbc_runs is not divisible by 10 or 20; should it be floored, rounded or ceiled?
