import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import control
from control.nichols import nichols_plot


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def data_lines(cplt):
    """All Line2D objects in cplt.lines, in order."""
    lines = []
    for entry in np.asarray(cplt.lines, dtype=object).ravel():
        lines.extend(entry)
    return lines


def legends(cplt):
    if cplt.legend is None:
        return []
    return [x for x in np.asarray(cplt.legend, dtype=object).ravel()
            if x is not None]


def assert_phase(got, expected, rtol=1e-6):
    # Whole turns of 360 degrees are removed. When no turn is needed, got is
    # unchanged, so tiny phases keep their full precision.
    got = np.asarray(got, dtype=float)
    expected = np.asarray(expected, dtype=float)
    turns = np.round((got - expected) / 360.0)
    np.testing.assert_allclose(got - 360.0 * turns, expected, rtol=rtol, atol=0)


def assert_db(got, expected, rtol=1e-6):
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


def lag():
    return control.tf([1], [1, 1], name="lag")


OMEGA = np.array([0.1, 1.0, 10.0])
# |1/(1+jw)| in dB = -10*log10(1 + w^2)
LAG_DB = np.array([
    -0.043213737826,  # -10*log10(1.01)
    -3.010299956640,  # -10*log10(2)
    -20.043213737826,  # -10*log10(101)
])
# phase = -atan(w) in degrees
LAG_DEG = np.array([
    -5.710593137500,  # -atan(0.1)
    -45.0,  # -atan(1)
    -84.289406862500,  # -atan(10) = -(90 - 5.7105931375)
])


def test_first_order_data_is_phase_deg_versus_magnitude_db():
    cplt = nichols_plot(lag(), OMEGA, grid=False)
    lines = data_lines(cplt)
    assert len(lines) == 1
    assert_phase(lines[0].get_xdata(), LAG_DEG)
    assert_db(lines[0].get_ydata(), LAG_DB)


def test_return_object_types():
    cplt = nichols_plot(lag(), OMEGA)
    assert isinstance(cplt, control.ControlPlot)
    assert isinstance(cplt.figure, matplotlib.figure.Figure)
    assert isinstance(cplt.axes, np.ndarray)
    assert cplt.axes.ndim == 2
    assert isinstance(cplt.axes[0, 0], matplotlib.axes.Axes)
    assert cplt.axes[0, 0].figure is cplt.figure
    assert isinstance(cplt.lines, np.ndarray)
    assert all(isinstance(x, matplotlib.lines.Line2D) for x in data_lines(cplt))


def test_lines_array_shape_matches_subplot_shape():
    cplt = nichols_plot([lag(), control.tf([2], [1, 1])], OMEGA)
    assert cplt.lines.shape == cplt.axes.shape


def test_frequency_response_data_input():
    omega = np.array([1.0, 2.0, 3.0])
    response = np.array([10.0 + 0j, -1j, 0.1j])
    cplt = nichols_plot(control.frd(response, omega), grid=False)
    line = data_lines(cplt)[0]
    # phases: angle(10) = 0, angle(-j) = -90, angle(0.1j) = +90
    assert_phase(line.get_xdata()[1:], [-90.0, 90.0])
    np.testing.assert_allclose(line.get_xdata()[0], 0.0, atol=1e-12)
    # 20*log10(10) = 20, 20*log10(1) = 0, 20*log10(0.1) = -20
    np.testing.assert_allclose(
        line.get_ydata(), [20.0, 0.0, -20.0], rtol=1e-9, atol=1e-12)


def test_very_low_frequency_gives_very_small_phase():
    omega = np.array([1e-12, 2e-12, 3e-12])
    cplt = nichols_plot(lag(), omega, grid=False)
    # -atan(w) ~ -w rad = -w * 57.29577951308232 deg
    assert_phase(data_lines(cplt)[0].get_xdata(), [
        -5.729577951308232e-11,
        -11.459155902616464e-11,
        -17.188733853924696e-11,
    ])


def test_very_high_frequency():
    omega = np.array([1e11, 1e12, 1e13])
    cplt = nichols_plot(lag(), omega, grid=False)
    line = data_lines(cplt)[0]
    # |G| ~ 1/w, so dB = -20*log10(w) = -220, -240, -260
    assert_db(line.get_ydata(), [-220.0, -240.0, -260.0])
    # -atan(w) = -90 + (1/w)*57.29577951 deg, which is -90 within 1e-9 deg
    assert_phase(line.get_xdata(), [-90.0, -90.0, -90.0])


@pytest.mark.parametrize("gain, offset_db", [
    (1e-12, -240.0),  # 20*log10(1e-12)
    (1e12, 240.0),  # 20*log10(1e12)
])
def test_extreme_gain(gain, offset_db):
    cplt = nichols_plot(control.tf([gain], [1, 1]), OMEGA, grid=False)
    line = data_lines(cplt)[0]
    assert_db(line.get_ydata(), offset_db + LAG_DB)  # gain dB + lag dB
    assert_phase(line.get_xdata(), LAG_DEG)  # positive gain adds no phase


def test_multiple_systems_one_line_each():
    cplt = nichols_plot(
        [lag(), control.tf([10], [1, 1])], OMEGA, grid=False)
    lines = data_lines(cplt)
    assert len(lines) == 2
    assert_db(lines[0].get_ydata(), LAG_DB)
    assert_db(lines[1].get_ydata(), 20.0 + LAG_DB)  # 20*log10(10) = 20


def test_second_call_with_new_omega():
    system = lag()
    nichols_plot(system, OMEGA, grid=False)
    plt.close("all")
    cplt = nichols_plot(system, np.array([2.0, 3.0, 4.0]), grid=False)
    line = data_lines(cplt)[0]
    # -10*log10(5), -10*log10(10), -10*log10(17)
    assert_db(line.get_ydata(),
              [-6.989700043360, -10.0, -12.304489213783])
    # -atan(2), -atan(3), -atan(4)
    assert_phase(line.get_xdata(),
                 [-63.434948822922, -71.565051177078, -75.963756532074])


def test_second_call_reuses_single_axes_and_returns_only_new_line():
    first = nichols_plot(lag(), OMEGA, grid=False)
    second = nichols_plot(control.tf([10], [1, 1]), OMEGA, grid=False)
    assert second.axes[0, 0] is first.axes[0, 0]
    lines = data_lines(second)
    assert len(lines) == 1
    assert_db(lines[0].get_ydata(), 20.0 + LAG_DB)  # 20*log10(10) = 20


def test_explicit_ax_is_used():
    fig, axs = plt.subplots(1, 2)
    cplt = nichols_plot(lag(), OMEGA, ax=axs[1], grid=False)
    assert cplt.axes[0, 0] is axs[1]
    assert cplt.figure is fig
    assert data_lines(cplt)[0].axes is axs[1]


def test_new_figure_when_current_has_several_axes():
    fig, _ = plt.subplots(1, 2)
    cplt = nichols_plot(lag(), OMEGA)
    assert cplt.figure is not fig


def test_format_string_and_keywords():
    cplt = nichols_plot(lag(), OMEGA, "r--", linewidth=3)
    line = data_lines(cplt)[0]
    assert matplotlib.colors.to_rgb(line.get_color()) == (1.0, 0.0, 0.0)
    assert line.get_linestyle() == "--"
    assert line.get_linewidth() == 3


def test_grid_adds_artists():
    def count(ax):
        return len(ax.lines) + len(ax.patches) + len(ax.collections)

    with_grid = count(nichols_plot(lag(), OMEGA, grid=True).axes[0, 0])
    plt.close("all")
    without = count(nichols_plot(lag(), OMEGA, grid=False).axes[0, 0])
    assert with_grid > without


def test_grid_default_follows_config_on_second_call(monkeypatch):
    def count():
        ax = nichols_plot(lag(), OMEGA).axes[0, 0]
        n = len(ax.lines) + len(ax.patches) + len(ax.collections)
        plt.close("all")
        return n

    monkeypatch.setitem(control.config.defaults, "nichols.grid", True)
    with_grid = count()
    monkeypatch.setitem(control.config.defaults, "nichols.grid", False)
    without = count()
    assert without == 1  # only the single response line
    assert with_grid > without


def test_custom_labels():
    cplt = nichols_plot(
        [lag(), control.tf([2], [1, 1])], OMEGA, label=["first", "second"])
    assert [x.get_label() for x in data_lines(cplt)] == ["first", "second"]
    texts = [t.get_text() for t in legends(cplt)[0].get_texts()]
    assert texts == ["first", "second"]


def test_no_legend_for_single_response():
    cplt = nichols_plot(lag(), OMEGA)
    assert legends(cplt) == []
    assert cplt.axes[0, 0].get_legend() is None


def test_show_legend_forces_and_hides():
    shown = nichols_plot(lag(), OMEGA, show_legend=True)
    assert len(legends(shown)) == 1
    plt.close("all")
    hidden = nichols_plot(
        [lag(), control.tf([2], [1, 1])], OMEGA, show_legend=False)
    assert legends(hidden) == []


def test_legend_loc_false_suppresses_legend():
    cplt = nichols_plot(
        [lag(), control.tf([2], [1, 1])], OMEGA, legend_loc=False)
    assert legends(cplt) == []


def test_title_is_set():
    cplt = nichols_plot(lag(), OMEGA, title="My Nichols title")
    titles = [cplt.axes[0, 0].get_title()]
    titles += [t.get_text() for t in cplt.figure.texts]
    assert "My Nichols title" in titles


def test_default_title_has_plot_type_and_system_name():
    cplt = nichols_plot(lag(), OMEGA)
    titles = [cplt.axes[0, 0].get_title()]
    titles += [t.get_text() for t in cplt.figure.texts]
    text = " ".join(titles)
    assert "nichols" in text.lower()
    assert "lag" in text


# LOOKS WRONG: the `label` description says "If sysdata is a list", I would expect "If data is a list", because the signature has no `sysdata` parameter.

# NOT SETTLED: the phase branch is not stated (wrapped or unwrapped, and which 360-degree offset), so the tests ignore whole turns; which range or continuity rule should the plotted phase follow?
