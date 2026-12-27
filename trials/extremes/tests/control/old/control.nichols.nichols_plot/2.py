import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import control
from control.nichols import nichols_plot

OMEGA = np.array([1.0, np.sqrt(3.0), 10.0])

# G(s) = 1/(s+1), G(jw) = 1/(1+jw)
# |G| in dB = -10*log10(1 + w^2), phase = -atan(w)
MAG_DB = np.array([
    -3.0102999566,   # -10*log10(1 + 1)   = -10*log10(2)
    -6.0205999133,   # -10*log10(1 + 3)   = -10*log10(4)
    -20.0432137378,  # -10*log10(1 + 100) = -10*log10(101)
])
PHASE_DEG = np.array([
    -45.0,           # -atan(1)
    -60.0,           # -atan(sqrt(3))
    -84.2894068625,  # -atan(10)
])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def first_order(gain=1.0, name="plant_a"):
    return control.tf([gain], [1, 1], name=name)


def data_lines(cplt):
    lines = []
    for entry in np.asarray(cplt.lines, dtype=object).flat:
        lines.extend(entry)
    return lines


def legends(fig):
    found = [a.get_legend() for a in fig.axes if a.get_legend() is not None]
    return found + list(fig.legends)


def legend_texts(fig):
    return [t.get_text() for leg in legends(fig) for t in leg.get_texts()]


def all_titles(fig):
    texts = [a.get_title() for a in fig.axes]
    texts += [t.get_text() for t in fig.texts]
    if fig._suptitle is not None:
        texts.append(fig._suptitle.get_text())
    return " ".join(texts)


def artist_count(ax):
    return len(ax.lines) + len(ax.patches) + len(ax.collections) + len(ax.texts)


def assert_curve(line, phase_deg, mag_db):
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    assert x.shape == phase_deg.shape
    assert y.shape == mag_db.shape
    # The phase branch is not documented, so compare modulo 360 degrees
    error = (x - phase_deg + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(error, 0.0, atol=1e-6)
    np.testing.assert_allclose(y, mag_db, atol=1e-6)


def test_returns_control_plot_with_figure_and_2d_axes():
    cplt = nichols_plot(first_order(), OMEGA)
    assert isinstance(cplt, control.ControlPlot)
    assert isinstance(cplt.figure, plt.Figure)
    assert isinstance(cplt.axes, np.ndarray)
    assert cplt.axes.shape == (1, 1)
    assert cplt.axes[0, 0].figure is cplt.figure


def test_lines_array_matches_subplot_shape():
    cplt = nichols_plot(first_order(), OMEGA)
    assert isinstance(cplt.lines, np.ndarray)
    assert cplt.lines.shape == cplt.axes.shape
    assert isinstance(cplt.lines[0, 0], list)
    assert all(isinstance(line, plt.Line2D) for line in cplt.lines[0, 0])


def test_single_system_curve_values():
    cplt = nichols_plot(first_order(), OMEGA)
    lines = data_lines(cplt)
    assert len(lines) == 1
    assert_curve(lines[0], PHASE_DEG, MAG_DB)
    assert lines[0] in cplt.axes[0, 0].get_lines()


def test_list_of_systems_gives_one_curve_each():
    cplt = nichols_plot(
        [first_order(), first_order(10.0, "plant_b")], OMEGA)
    lines = data_lines(cplt)
    assert len(lines) == 2
    assert_curve(lines[0], PHASE_DEG, MAG_DB)
    # gain of 10 adds 20*log10(10) = 20 dB and no phase
    assert_curve(lines[1], PHASE_DEG, MAG_DB + 20.0)


def test_frequency_response_data_input():
    # 10j: 20*log10(10) = 20 dB, +90 deg
    # -1:  20*log10(1)  = 0 dB, 180 deg
    # -0.1j: 20*log10(0.1) = -20 dB, -90 deg
    response = np.array([10j, -1 + 0j, -0.1j])
    data = control.frd(response, np.array([1.0, 2.0, 3.0]))
    lines = data_lines(nichols_plot(data))
    assert len(lines) == 1
    assert_curve(lines[0], np.array([90.0, 180.0, -90.0]),
                 np.array([20.0, 0.0, -20.0]))


def test_default_frequency_range_points_lie_on_response():
    line = data_lines(nichols_plot(first_order()))[0]
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    assert len(x) > 1
    # For 1/(1+jw): |G| = cos(phase), so dB = 20*log10(cos(phase))
    np.testing.assert_allclose(
        10 ** (y / 20.0), np.cos(np.deg2rad(x)), atol=1e-6)


def test_format_string_applies_to_all_lines():
    cplt = nichols_plot(
        [first_order(), first_order(10.0, "plant_b")], None, "r--")
    lines = data_lines(cplt)
    assert len(lines) == 2
    for line in lines:
        assert matplotlib.colors.same_color(line.get_color(), "r")
        assert line.get_linestyle() == "--"


def test_line_keywords_are_passed_to_matplotlib():
    line = data_lines(nichols_plot(
        first_order(), OMEGA, linewidth=3.5, marker="o"))[0]
    assert line.get_linewidth() == 3.5
    assert line.get_marker() == "o"


def test_rcparams_override_is_used():
    line = data_lines(nichols_plot(
        first_order(), OMEGA, rcParams={"lines.linewidth": 4.5}))[0]
    assert line.get_linewidth() == 4.5


def test_grid_is_on_by_default():
    default = artist_count(nichols_plot(first_order(), OMEGA).axes[0, 0])
    plt.close("all")
    on = artist_count(
        nichols_plot(first_order(), OMEGA, grid=True).axes[0, 0])
    plt.close("all")
    off = artist_count(
        nichols_plot(first_order(), OMEGA, grid=False).axes[0, 0])
    assert default == on
    assert on > off


def test_grid_default_follows_config(monkeypatch):
    off = artist_count(
        nichols_plot(first_order(), OMEGA, grid=False).axes[0, 0])
    plt.close("all")
    monkeypatch.setitem(control.config.defaults, "nichols.grid", False)
    configured = artist_count(
        nichols_plot(first_order(), OMEGA).axes[0, 0])
    assert configured == off


def test_draws_on_given_axes():
    fig, axs = plt.subplots(1, 2)
    cplt = nichols_plot(first_order(), OMEGA, ax=axs[1])
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is axs[1]
    assert data_lines(cplt)[0] in axs[1].get_lines()
    assert len(axs[0].get_lines()) == 0


def test_uses_current_figure_with_single_axes():
    fig, ax = plt.subplots()
    cplt = nichols_plot(first_order(), OMEGA)
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is ax


def test_new_figure_when_current_has_several_axes():
    fig, axs = plt.subplots(1, 2)
    cplt = nichols_plot(first_order(), OMEGA)
    assert cplt.figure is not fig
    assert all(len(a.get_lines()) == 0 for a in axs)


def test_custom_title():
    cplt = nichols_plot(first_order(), OMEGA, title="My special title")
    assert "My special title" in all_titles(cplt.figure)


def test_default_title_has_plot_type_and_system_name():
    cplt = nichols_plot(first_order(), OMEGA)
    title = all_titles(cplt.figure)
    assert "nichols" in title.lower()
    assert "plant_a" in title


def test_no_legend_for_single_response():
    cplt = nichols_plot(first_order(), OMEGA)
    assert legends(cplt.figure) == []


def test_legend_for_multiple_responses():
    cplt = nichols_plot(
        [first_order(), first_order(10.0, "plant_b")], OMEGA)
    assert legend_texts(cplt.figure) == ["plant_a", "plant_b"]
    assert isinstance(cplt.legend, np.ndarray)
    assert cplt.legend.ndim == 2
    assert cplt.legend[0, 0] in legends(cplt.figure)


def test_labels_replace_automatic_labels():
    cplt = nichols_plot(
        [first_order(), first_order(10.0, "plant_b")], OMEGA,
        label=["first", "second"])
    assert [line.get_label() for line in data_lines(cplt)] == [
        "first", "second"]
    assert legend_texts(cplt.figure) == ["first", "second"]


def test_single_string_label():
    cplt = nichols_plot(first_order(), OMEGA, label="only one")
    assert data_lines(cplt)[0].get_label() == "only one"


def test_show_legend_true_forces_legend():
    cplt = nichols_plot(first_order(), OMEGA, show_legend=True)
    assert legend_texts(cplt.figure) == ["plant_a"]


def test_show_legend_false_hides_legend():
    cplt = nichols_plot(
        [first_order(), first_order(10.0, "plant_b")], OMEGA,
        show_legend=False)
    assert legends(cplt.figure) == []


def test_legend_loc_shows_legend_for_single_response():
    cplt = nichols_plot(first_order(), OMEGA, legend_loc="lower right")
    assert len(legends(cplt.figure)) == 1


def test_legend_loc_false_suppresses_legend():
    cplt = nichols_plot(
        [first_order(), first_order(10.0, "plant_b")], OMEGA,
        legend_loc=False)
    assert legends(cplt.figure) == []


# LOOKS WRONG: `label` says "If sysdata is a list", I would expect "If data is a list", because the signature has no `sysdata` parameter.

# NOT SETTLED: phase branch: should the plotted phase be wrapped to a particular 360 degree interval or unwrapped, and from which starting value?
# NOT SETTLED: `omega` as "list or bounds": how is a two-element input told apart, as two frequencies or as the limits of a range?
