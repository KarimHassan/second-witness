import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

import control as ct
from control.freqplot import singular_values_plot


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def lag(gain=1.0):
    # G(s) = gain / (s + 1)
    return ct.ss([[-1.0]], [[1.0]], [[gain]], [[0.0]])


def static(D):
    return ct.ss([], [], [], D)


def curves(cplt, system=0):
    """y data of one system's lines, sorted at each frequency (ascending)."""
    return np.sort(np.array([ln.get_ydata() for ln in cplt.lines[system]]), axis=0)


W = np.array([0.5, 1.0, 2.0])
# |1/(jw+1)| = 1/sqrt(1 + w^2): 1/sqrt(1.25), 1/sqrt(2), 1/sqrt(5)
LAG = 1 / np.sqrt([1.25, 2.0, 5.0])


def test_siso_values_and_frequencies():
    cplt = singular_values_plot(lag(), W)
    assert len(cplt.lines) == 1
    assert len(cplt.lines[0]) == 1
    close(cplt.lines[0][0].get_xdata(), W)
    close(cplt.lines[0][0].get_ydata(), LAG)


def test_returned_figure_holds_the_lines():
    cplt = singular_values_plot(lag(), W)
    line = cplt.lines[0][0]
    assert line.axes in list(np.ravel(cplt.axes))
    assert line.axes.figure is cplt.figure


def test_mimo_singular_values():
    # D = [[3,0],[4,5]], D^T D = [[25,20],[20,25]], eigenvalues 45 and 5
    cplt = singular_values_plot(static([[3.0, 0.0], [4.0, 5.0]]), W)
    assert len(cplt.lines[0]) == 2
    close(curves(cplt), [[np.sqrt(5)] * 3, [np.sqrt(45)] * 3])


def test_non_square_system():
    # D D^T = diag(9, 16), so singular values are 3 and 4
    cplt = singular_values_plot(static([[3.0, 0.0, 0.0], [0.0, 0.0, 4.0]]), W)
    assert len(cplt.lines[0]) == 2
    close(curves(cplt), [[3.0] * 3, [4.0] * 3])


def test_complex_frequency_response_data():
    H = np.zeros((2, 2, 3), dtype=complex)
    H[0, 0, :] = [1j, 3 + 4j, -2j]  # magnitudes 1, 5, 2
    H[1, 1, :] = [2.0, 1.0, 7j]  # magnitudes 2, 1, 7
    cplt = singular_values_plot(ct.frd(H, W))
    close(cplt.lines[0][0].get_xdata(), W)
    # sorted at each frequency: (1,2), (1,5), (2,7)
    close(curves(cplt), [[1.0, 1.0, 2.0], [2.0, 5.0, 7.0]])


def test_db():
    cplt = singular_values_plot(lag(10.0), W, dB=True)
    # 20 log10(10 / sqrt(1 + w^2)) = 20 - 10 log10(1 + w^2)
    close(cplt.lines[0][0].get_ydata(), 20 - 10 * np.log10([1.25, 2.0, 5.0]))


def test_hz_converts_frequency_axis_only():
    cplt = singular_values_plot(lag(), W, Hz=True)
    # f = w / (2 pi); the gain is still evaluated at w
    close(cplt.lines[0][0].get_xdata(), W / (2 * np.pi))
    close(cplt.lines[0][0].get_ydata(), LAG)


def test_omega_limits_and_num():
    cplt = singular_values_plot(lag(), omega_limits=[0.1, 10.0], omega_num=7)
    x = cplt.lines[0][0].get_xdata()
    assert len(x) == 7
    close([x[0], x[-1]], [0.1, 10.0])
    close(cplt.lines[0][0].get_ydata(), 1 / np.sqrt(1 + x**2))


def test_two_element_omega_is_limits():
    cplt = singular_values_plot(lag(), [0.1, 10.0], omega_num=9)
    x = cplt.lines[0][0].get_xdata()
    assert len(x) == 9
    close([x[0], x[-1]], [0.1, 10.0])


def test_omega_limits_in_hz():
    cplt = singular_values_plot(
        lag(), omega_limits=[1.0, 100.0], omega_num=5, Hz=True)
    f = cplt.lines[0][0].get_xdata()
    close([f[0], f[-1]], [1.0, 100.0])
    # w = 2 pi f
    close(cplt.lines[0][0].get_ydata(), 1 / np.sqrt(1 + (2 * np.pi * f) ** 2))


def test_very_small_gain():
    cplt = singular_values_plot(lag(1e-12), W)
    # 1e-12 / sqrt(1 + w^2)
    close(cplt.lines[0][0].get_ydata(), 1e-12 * LAG)


def test_very_large_gain():
    cplt = singular_values_plot(lag(1e12), W)
    # 1e12 / sqrt(1 + w^2)
    close(cplt.lines[0][0].get_ydata(), 1e12 * LAG)


def test_very_high_frequency():
    w = np.array([1e11, 1e12, 1e13])
    cplt = singular_values_plot(lag(), w)
    # 1 / sqrt(1 + w^2) = 1 / w to within 1 part in 1e22
    close(cplt.lines[0][0].get_xdata(), w)
    close(cplt.lines[0][0].get_ydata(), [1e-11, 1e-12, 1e-13])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_mimo_extreme_scale(scale):
    D = scale * np.array([[3.0, 0.0], [4.0, 5.0]])
    cplt = singular_values_plot(static(D), W)
    # singular values scale with the matrix: scale*sqrt(5), scale*sqrt(45)
    close(curves(cplt),
          [[scale * np.sqrt(5)] * 3, [scale * np.sqrt(45)] * 3])


def test_multiple_systems():
    cplt = singular_values_plot([lag(), lag(2.0)], W)
    assert len(cplt.lines) == 2
    close(cplt.lines[0][0].get_ydata(), LAG)
    close(cplt.lines[1][0].get_ydata(), 2 * LAG)
    assert (to_rgba(cplt.lines[0][0].get_color())
            != to_rgba(cplt.lines[1][0].get_color()))


def test_labels_replaced():
    cplt = singular_values_plot(
        [lag(), lag(2.0)], W, label=["first", "second"])
    assert cplt.lines[0][0].get_label() == "first"
    assert cplt.lines[1][0].get_label() == "second"


def test_no_legend_for_single_response():
    cplt = singular_values_plot(lag(), W)
    assert all(item is None for item in np.ravel(cplt.legend))


def test_format_string():
    cplt = singular_values_plot(lag(), None, "r--")
    line = cplt.lines[0][0]
    assert to_rgba(line.get_color()) == to_rgba("r")
    assert line.get_linestyle() == "--"


def test_color_and_line_keywords():
    cplt = singular_values_plot(lag(), W, color="g", linewidth=3.5)
    line = cplt.lines[0][0]
    assert to_rgba(line.get_color()) == to_rgba("g")
    assert line.get_linewidth() == 3.5


def test_given_axes_used():
    fig, ax = plt.subplots()
    cplt = singular_values_plot(lag(), W, ax=ax)
    assert cplt.lines[0][0].axes is ax
    assert cplt.figure is fig


def test_plot_false_legacy_values():
    result = singular_values_plot(lag(), W, plot=False)
    close(np.ravel(result[0]), LAG)
    close(np.ravel(result[-1]), W)
    assert plt.get_fignums() == []


def test_plot_false_frequency_stays_in_rad_per_sec():
    result = singular_values_plot(lag(), W, plot=False, Hz=True)
    close(np.ravel(result[-1]), W)


def test_plot_false_list_of_systems():
    result = singular_values_plot([lag(1e-12), lag(1e12)], W, plot=False)
    close(np.ravel(result[0][0]), 1e-12 * LAG)
    close(np.ravel(result[0][1]), 1e12 * LAG)


def test_second_call_with_new_omega():
    sys = lag()
    singular_values_plot(sys, W)
    plt.close("all")
    cplt = singular_values_plot(sys, [3.0, 4.0, 7.0])
    close(cplt.lines[0][0].get_xdata(), [3.0, 4.0, 7.0])
    # 1/sqrt(1+9), 1/sqrt(1+16), 1/sqrt(1+49)
    close(cplt.lines[0][0].get_ydata(), 1 / np.sqrt([10.0, 17.0, 50.0]))


def test_second_call_with_new_db_on_same_data():
    data = ct.frd(np.array([10.0, 100.0, 1000.0]), W)
    first = singular_values_plot(data)
    close(first.lines[0][0].get_ydata(), [10.0, 100.0, 1000.0])
    plt.close("all")
    second = singular_values_plot(data, dB=True)
    # 20 log10 of 10, 100, 1000
    close(second.lines[0][0].get_ydata(), [20.0, 40.0, 60.0])
    plt.close("all")
    third = singular_values_plot(data)
    close(third.lines[0][0].get_ydata(), [10.0, 100.0, 1000.0])


def test_second_call_after_changing_hz_default(monkeypatch):
    sys = lag()
    monkeypatch.setitem(ct.config.defaults, "freqplot.Hz", False)
    first = singular_values_plot(sys, W)
    close(first.lines[0][0].get_xdata(), W)
    plt.close("all")
    monkeypatch.setitem(ct.config.defaults, "freqplot.Hz", True)
    second = singular_values_plot(sys, W)
    # f = w / (2 pi)
    close(second.lines[0][0].get_xdata(), W / (2 * np.pi))


# LOOKS WRONG: legacy return is stated as (mag, phase, omega), I would expect (singular values, omega), because singular values have no phase.
# LOOKS WRONG: `plot` says legacy values are returned whenever it is given, but Notes says only for plot=False, so the return type for plot=True is contradictory.
# LOOKS WRONG: `grid` is said to apply to "gain and phase plots", I would expect only the singular value plot, because this function has no phase plot.
# NOT SETTLED: For MIMO systems, what are the axis order of the legacy `mag` array and the order of the lines: by frequency or singular value first, and largest first?
