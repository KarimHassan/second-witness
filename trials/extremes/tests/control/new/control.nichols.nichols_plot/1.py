import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

import control as ct
from control.nichols import nichols_plot


def _run(data, *args, **kwargs):
    plt.close("all")
    return nichols_plot(data, *args, **kwargs)


def _lines(cplt):
    return [line for cell in np.ravel(cplt.lines) for line in cell]


def _xy(line):
    return (np.asarray(line.get_xdata(), dtype=float),
            np.asarray(line.get_ydata(), dtype=float))


def _assert_phase(got, expected):
    # Phase is only compared up to a multiple of 360 degrees
    diff = (np.asarray(got) - np.asarray(expected) + 180.0) % 360.0 - 180.0
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(diff, 0.0, rtol=0, atol=1e-7)


def _titles(cplt):
    texts = [ax.get_title() for ax in cplt.figure.axes]
    if cplt.figure._suptitle is not None:
        texts.append(cplt.figure._suptitle.get_text())
    return " ".join(texts)


OMEGA = np.array([0.5, 1.0, 2.0, 4.0])


def _first_order(gain, omega):
    # H = gain/(1 + jw): dB = 20 log10(gain) - 10 log10(1 + w^2),
    # phase = -atan(w) in degrees
    db = 20 * np.log10(gain) - 10 * np.log10(1 + omega**2)
    phase = -np.degrees(np.arctan(omega))
    return phase, db


def test_returns_controlplot_with_figure_and_2d_axes():
    cplt = _run(ct.tf([10], [1, 1]), OMEGA)
    assert isinstance(cplt, ct.ControlPlot)
    assert isinstance(cplt.figure, plt.Figure)
    assert isinstance(cplt.axes, np.ndarray)
    assert cplt.axes.shape == (1, 1)  # one Nichols chart, one subplot
    assert cplt.axes[0, 0].figure is cplt.figure


def test_lines_array_shape_matches_subplots():
    cplt = _run(ct.tf([10], [1, 1]), OMEGA)
    assert cplt.lines.shape == cplt.axes.shape
    assert len(_lines(cplt)) == 1  # one system, one line
    assert isinstance(_lines(cplt)[0], matplotlib.lines.Line2D)


def test_x_is_phase_degrees_and_y_is_magnitude_db():
    cplt = _run(ct.tf([10], [1, 1]), OMEGA)
    x, y = _xy(_lines(cplt)[0])
    # H = 10/(1 + jw): dB = 20 - 10 log10(1 + w^2), phase = -atan(w)
    phase, db = _first_order(10, OMEGA)
    _assert_phase(x, phase)
    np.testing.assert_allclose(y, db, rtol=1e-6)


def test_frequency_response_data_input():
    omega = np.array([1.0, 2.0, 3.0])
    resp = np.array([100j, -10j, 0.1 + 0.1j])
    cplt = _run(ct.frd(resp, omega))
    x, y = _xy(_lines(cplt)[0])
    # phase of 100j = 90, of -10j = -90, of 0.1+0.1j = 45 degrees
    _assert_phase(x, np.array([90.0, -90.0, 45.0]))
    # 20 log10(100) = 40, 20 log10(10) = 20, 10 log10(0.1^2 + 0.1^2)
    np.testing.assert_allclose(y, [40.0, 20.0, 10 * np.log10(0.02)],
                               rtol=1e-6)


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain(gain):
    cplt = _run(ct.tf([gain], [1, 1]), OMEGA)
    x, y = _xy(_lines(cplt)[0])
    # dB = 20 log10(gain) - 10 log10(1 + w^2), about -240 or +240
    phase, db = _first_order(gain, OMEGA)
    _assert_phase(x, phase)
    np.testing.assert_allclose(y, db, rtol=1e-6)


def test_very_small_phase_at_tiny_frequency():
    omega = np.array([1e-12, 2e-12, 4e-12])
    cplt = _run(ct.tf([1], [1, 1]), omega)
    x, _ = _xy(_lines(cplt)[0])
    # phase = -atan(w) = -w rad for tiny w = -w * 180/pi degrees
    np.testing.assert_allclose(x, -omega * 180 / np.pi, rtol=1e-6)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_rescaled_time_units(scale):
    omega = scale * OMEGA
    cplt = _run(ct.tf([10], [1 / scale, 1]), omega)
    x, y = _xy(_lines(cplt)[0])
    # H(j scale*w) = 10/(1 + jw): same values as the unscaled system
    phase, db = _first_order(10, OMEGA)
    _assert_phase(x, phase)
    np.testing.assert_allclose(y, db, rtol=1e-6)


def test_second_call_with_new_omega_on_same_system():
    sys = ct.tf([10], [1, 1])
    _run(sys, OMEGA)
    new_omega = np.array([3.0, 5.0, 7.0])
    cplt = _run(sys, new_omega)
    x, y = _xy(_lines(cplt)[0])
    # dB = 20 - 10 log10(1 + w^2), phase = -atan(w) at the new w
    phase, db = _first_order(10, new_omega)
    _assert_phase(x, phase)
    np.testing.assert_allclose(y, db, rtol=1e-6)


def test_second_call_with_changed_grid_config():
    sys = ct.tf([10], [1, 1])
    old = ct.config.defaults["nichols.grid"]
    try:
        ct.config.defaults["nichols.grid"] = True
        with_grid = len(_run(sys, OMEGA).axes[0, 0].get_lines())
        ct.config.defaults["nichols.grid"] = False
        without_grid = len(_run(sys, OMEGA).axes[0, 0].get_lines())
    finally:
        ct.config.defaults["nichols.grid"] = old
    assert with_grid > without_grid


def test_grid_keyword():
    sys = ct.tf([10], [1, 1])
    with_grid = len(_run(sys, OMEGA, grid=True).axes[0, 0].get_lines())
    without_grid = len(_run(sys, OMEGA, grid=False).axes[0, 0].get_lines())
    assert with_grid > without_grid


def test_list_of_systems_gives_all_lines_and_legend():
    systems = [ct.tf([10], [1, 1]), ct.tf([100], [1, 1])]
    cplt = _run(systems, OMEGA, label=["first", "second"])
    lines = _lines(cplt)
    assert [line.get_label() for line in lines] == ["first", "second"]
    for line, gain in zip(lines, [10, 100]):
        x, y = _xy(line)
        # dB = 20 log10(gain) - 10 log10(1 + w^2), phase = -atan(w)
        phase, db = _first_order(gain, OMEGA)
        _assert_phase(x, phase)
        np.testing.assert_allclose(y, db, rtol=1e-6)
    legend = cplt.axes[0, 0].get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["first", "second"]


def test_no_legend_for_single_response():
    cplt = _run(ct.tf([10], [1, 1]), OMEGA)
    assert cplt.axes[0, 0].get_legend() is None


def test_show_legend_forces_legend_on_and_off():
    sys = ct.tf([10], [1, 1])
    cplt = _run(sys, OMEGA, show_legend=True)
    assert cplt.axes[0, 0].get_legend() is not None
    cplt = _run([sys, ct.tf([1], [1, 2])], OMEGA, show_legend=False)
    assert cplt.axes[0, 0].get_legend() is None


def test_format_string_and_line_keywords():
    cplt = _run(ct.tf([10], [1, 1]), OMEGA, "r--", linewidth=3)
    line = _lines(cplt)[0]
    assert to_rgba(line.get_color()) == to_rgba("r")
    assert line.get_linestyle() == "--"
    assert line.get_linewidth() == 3


def test_given_axes_is_used():
    plt.close("all")
    fig, ax = plt.subplots()
    cplt = nichols_plot(ct.tf([10], [1, 1]), OMEGA, ax=ax)
    assert cplt.axes[0, 0] is ax
    assert cplt.figure is fig
    assert _lines(cplt)[0].axes is ax


def test_custom_title():
    cplt = _run(ct.tf([10], [1, 1]), OMEGA, title="My custom title")
    assert "My custom title" in _titles(cplt)


def test_default_title_contains_system_name():
    cplt = _run(ct.tf([10], [1, 1], name="plant_abc"), OMEGA)
    assert "plant_abc" in _titles(cplt)


# NOT SETTLED: phase branch of the plotted curve, so tests compare it modulo 360 degrees: should phase be unwrapped, and from which starting value?
# NOT SETTLED: omega may be a "list or bounds": is a two-element input two frequencies to plot or the limits of a range, and which container types mean which?
