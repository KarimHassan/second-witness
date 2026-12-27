import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

import control
from control.freqplot import singular_values_plot, singular_values_response

W = np.array([0.1, 1.0, 10.0])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def lag(gain=1.0, pole=1.0):
    # G(s) = gain * pole / (s + pole)
    return control.ss([[-pole]], [[pole]], [[gain]], [[0.0]])


def static(D):
    return control.ss([], [], [], D)


def lag_mag(w, gain=1.0, pole=1.0):
    # |G(jw)| = gain / sqrt(1 + (w/pole)^2)
    return gain / np.sqrt(1.0 + (np.asarray(w) / pole) ** 2)


def ydata(lines):
    # one row per line, sorted at each frequency so line order does not matter
    return np.sort(np.vstack([line.get_ydata() for line in lines]), axis=0)


def close(got, expected, rtol=1e-6):
    np.testing.assert_allclose(got, expected, rtol=rtol)


def test_siso_values_and_frequencies():
    cplt = singular_values_plot(lag(), W)
    assert len(cplt.lines) == 1
    assert len(cplt.lines[0]) == 1
    line = cplt.lines[0][0]
    close(line.get_xdata(), W)
    # 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    close(line.get_ydata(), 1.0 / np.sqrt([1.01, 2.0, 101.0]))


def test_returned_axes_and_figure():
    cplt = singular_values_plot(lag(), W)
    assert cplt.axes.shape == (1, 1)
    assert cplt.axes[0, 0].figure is cplt.figure
    assert cplt.lines[0][0].axes is cplt.axes[0, 0]


def test_mimo_nondiagonal_gain():
    cplt = singular_values_plot(static([[3.0, 0.0], [4.0, 5.0]]), W)
    assert len(cplt.lines[0]) == 2
    # D^T D = [[25, 20], [20, 25]], eigenvalues 5 and 45
    expected = np.outer(np.sqrt([5.0, 45.0]), np.ones(3))
    close(ydata(cplt.lines[0]), expected)


def test_nonsquare_system_has_min_dimension_lines():
    cplt = singular_values_plot(static([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), W)
    assert len(cplt.lines[0]) == 2  # min(2, 3) = 2
    # singular values are 1 and 2
    close(ydata(cplt.lines[0]), [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])


def test_dB():
    cplt = singular_values_plot(lag(10.0), W, dB=True)
    # 20 log10(10 / sqrt(1 + w^2)) = 20 - 10 log10(1 + w^2)
    close(cplt.lines[0][0].get_ydata(),
          20.0 - 10.0 * np.log10([1.01, 2.0, 101.0]))


def test_Hz():
    cplt = singular_values_plot(lag(), W, Hz=True)
    line = cplt.lines[0][0]
    close(line.get_xdata(), W / (2 * np.pi))  # f = w / 2 pi
    close(line.get_ydata(), 1.0 / np.sqrt([1.01, 2.0, 101.0]))


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain_mimo(gain):
    D = gain * np.array([[3.0, 0.0], [4.0, 5.0]])
    cplt = singular_values_plot(static(D), W)
    # gain * sqrt(5) and gain * sqrt(45)
    expected = gain * np.outer(np.sqrt([5.0, 45.0]), np.ones(3))
    close(ydata(cplt.lines[0]), expected)


@pytest.mark.parametrize("gain, db", [(1e-12, -240.0), (1e12, 240.0)])
def test_extreme_gain_dB(gain, db):
    cplt = singular_values_plot(static([[gain]]), W, dB=True)
    # 20 log10(1e-12) = -240, 20 log10(1e12) = 240
    close(cplt.lines[0][0].get_ydata(), [db, db, db])


def test_very_high_frequency_gives_very_small_value():
    w = np.array([1e11, 1e12])
    cplt = singular_values_plot(lag(), w)
    close(cplt.lines[0][0].get_xdata(), w)
    # 1/sqrt(1 + 1e22) = 1e-11, 1/sqrt(1 + 1e24) = 1e-12
    close(cplt.lines[0][0].get_ydata(), [1e-11, 1e-12])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_extreme_time_scale(scale):
    w = scale * W
    cplt = singular_values_plot(lag(pole=scale), w)
    close(cplt.lines[0][0].get_xdata(), w)
    # w/pole = 0.1, 1, 10, so same magnitudes as the unit-pole case
    close(cplt.lines[0][0].get_ydata(), 1.0 / np.sqrt([1.01, 2.0, 101.0]))


def test_list_of_systems_lines_and_colors():
    cplt = singular_values_plot([lag(1.0), lag(5.0)], W)
    assert len(cplt.lines) == 2
    close(cplt.lines[0][0].get_ydata(), lag_mag(W, 1.0))
    close(cplt.lines[1][0].get_ydata(), lag_mag(W, 5.0))
    assert (to_rgba(cplt.lines[0][0].get_color())
            != to_rgba(cplt.lines[1][0].get_color()))


def test_response_data_input():
    response = singular_values_response(lag(2.0), W)
    cplt = singular_values_plot(response)
    close(cplt.lines[0][0].get_xdata(), W)
    close(cplt.lines[0][0].get_ydata(), lag_mag(W, 2.0))


def test_omega_num_ignored_for_response_data():
    response = singular_values_response(lag(), W)
    cplt = singular_values_plot(response, omega_num=17)
    close(cplt.lines[0][0].get_xdata(), W)


def test_omega_limits_and_omega_num():
    cplt = singular_values_plot(lag(), omega_limits=[0.01, 100.0],
                                omega_num=23)
    x = np.asarray(cplt.lines[0][0].get_xdata())
    assert len(x) == 23
    close([x.min(), x.max()], [0.01, 100.0])
    close(cplt.lines[0][0].get_ydata(), lag_mag(x))


def test_omega_limits_in_Hz():
    cplt = singular_values_plot(lag(), omega_limits=[0.1, 10.0], Hz=True)
    x = np.asarray(cplt.lines[0][0].get_xdata())
    close([x.min(), x.max()], [0.1, 10.0])
    # x is in Hz, so w = 2 pi x
    close(cplt.lines[0][0].get_ydata(), lag_mag(2 * np.pi * x))


def test_two_element_omega_list_is_limits():
    first = singular_values_plot(lag(), [0.01, 100.0], omega_num=11)
    x1 = np.array(first.lines[0][0].get_xdata())
    plt.close("all")
    second = singular_values_plot(lag(), omega_limits=[0.01, 100.0],
                                  omega_num=11)
    assert len(x1) == 11
    close(x1, second.lines[0][0].get_xdata())


def test_format_string_and_line_keywords():
    cplt = singular_values_plot(lag(), None, "--", linewidth=3.5)
    line = cplt.lines[0][0]
    assert line.get_linestyle() == "--"
    assert line.get_linewidth() == 3.5


def test_color_keyword():
    cplt = singular_values_plot(static([[1.0, 0.0], [0.0, 2.0]]), W,
                                color="red")
    for line in cplt.lines[0]:
        assert to_rgba(line.get_color()) == to_rgba("red")


def test_custom_labels():
    cplt = singular_values_plot([lag(1.0), lag(2.0)], W,
                                label=["first", "second"])
    assert cplt.lines[0][0].get_label() == "first"
    assert cplt.lines[1][0].get_label() == "second"


def test_title():
    cplt = singular_values_plot(lag(), W, title="My singular values")
    texts = [ax.get_title() for ax in cplt.figure.axes]
    if cplt.figure._suptitle is not None:
        texts.append(cplt.figure._suptitle.get_text())
    assert "My singular values" in texts


def test_no_legend_for_single_siso_response():
    cplt = singular_values_plot(lag(), W)
    assert cplt.axes[0, 0].get_legend() is None


def test_legend_for_multiple_systems():
    cplt = singular_values_plot([lag(1.0), lag(2.0)], W)
    assert cplt.axes[0, 0].get_legend() is not None


@pytest.mark.parametrize("kwargs", [{"show_legend": False},
                                    {"legend_loc": False}])
def test_legend_suppressed(kwargs):
    cplt = singular_values_plot([lag(1.0), lag(2.0)], W, **kwargs)
    assert cplt.axes[0, 0].get_legend() is None


def test_show_legend_forced():
    cplt = singular_values_plot(lag(), W, show_legend=True)
    assert cplt.axes[0, 0].get_legend() is not None


@pytest.mark.parametrize("grid", [True, False])
def test_grid(grid):
    cplt = singular_values_plot(lag(), W, grid=grid)
    cplt.figure.canvas.draw()
    lines = cplt.axes[0, 0].xaxis.get_gridlines()
    assert any(line.get_visible() for line in lines) is grid


def test_explicit_axes():
    fig, axs = plt.subplots(1, 2)
    cplt = singular_values_plot(lag(), W, ax=axs[1])
    assert cplt.axes[0, 0] is axs[1]
    assert cplt.figure is fig
    assert len(axs[0].get_lines()) == 0


def test_current_single_axes_is_used():
    fig, ax = plt.subplots()
    cplt = singular_values_plot(lag(), W)
    assert cplt.axes[0, 0] is ax


def test_new_figure_when_current_has_several_axes():
    fig, _ = plt.subplots(1, 2)
    cplt = singular_values_plot(lag(), W)
    assert cplt.figure is not fig


def test_plot_false_siso_returns_values_without_plot():
    result = singular_values_plot(lag(2.0), W, plot=False)
    close(np.ravel(result[0]), lag_mag(W, 2.0))
    close(np.ravel(result[-1]), W)
    assert plt.get_fignums() == []


def test_plot_false_frequency_stays_in_rad_per_sec():
    result = singular_values_plot(lag(), W, plot=False, Hz=True)
    close(np.ravel(result[-1]), W)


def test_plot_false_list_of_systems():
    result = singular_values_plot([lag(1.0), lag(3.0)], W, plot=False)
    mag, omega = result[0], result[-1]
    assert len(mag) == 2
    assert len(omega) == 2
    for k, gain in enumerate([1.0, 3.0]):
        close(np.ravel(mag[k]), lag_mag(W, gain))
        close(np.ravel(omega[k]), W)


def test_second_call_same_response_with_new_settings():
    response = singular_values_response(lag(10.0), W)
    singular_values_plot(response)
    plt.close("all")
    second = singular_values_plot(response, dB=True, Hz=True)
    close(second.lines[0][0].get_xdata(), W / (2 * np.pi))
    # 20 - 10 log10(1 + w^2)
    close(second.lines[0][0].get_ydata(),
          20.0 - 10.0 * np.log10([1.01, 2.0, 101.0]))
    plt.close("all")
    third = singular_values_plot(response)
    close(third.lines[0][0].get_xdata(), W)
    close(third.lines[0][0].get_ydata(), lag_mag(W, 10.0))


def test_second_call_same_system_with_new_omega():
    system = lag()
    singular_values_plot(system, W)
    plt.close("all")
    w = np.array([2.0, 3.0, 4.0])
    cplt = singular_values_plot(system, w)
    close(cplt.lines[0][0].get_xdata(), w)
    # 1/sqrt(5), 1/sqrt(10), 1/sqrt(17)
    close(cplt.lines[0][0].get_ydata(), 1.0 / np.sqrt([5.0, 10.0, 17.0]))


def test_second_call_after_changing_Hz_default(monkeypatch):
    response = singular_values_response(lag(), W)
    monkeypatch.setitem(control.config.defaults, "freqplot.Hz", False)
    first = singular_values_plot(response)
    close(first.lines[0][0].get_xdata(), W)
    plt.close("all")
    monkeypatch.setitem(control.config.defaults, "freqplot.Hz", True)
    second = singular_values_plot(response)
    close(second.lines[0][0].get_xdata(), W / (2 * np.pi))  # w / 2 pi


# LOOKS WRONG: plot=False is said to return mag, phase (radians) and omega, I would expect only singular values and omega, because singular values are real and non-negative and have no phase.
# LOOKS WRONG: legend_loc says there is no legend for a single response, while show_legend says one appears with more than one line on an axis, and these conflict for a single MIMO system with several singular values.
# LOOKS WRONG: grid is said to apply to "gain and phase plots", I would expect only the singular value plot, because this function has no phase plot.
# NOT SETTLED: Does dB=True also convert the magnitudes returned when plot is given, or does it affect only the plotted lines?
# NOT SETTLED: In what order are a system's singular values arranged in cplt.lines and in the returned magnitude array (largest first or otherwise, and along which axis)?
