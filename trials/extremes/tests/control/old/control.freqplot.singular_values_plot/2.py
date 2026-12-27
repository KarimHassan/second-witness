import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

import control
from control.freqplot import singular_values_plot

W = np.array([0.1, 1.0, 10.0])

# |1/(jw+1)| = 1/sqrt(1 + w^2)
#   w=0.1: 1/sqrt(1.01) = 0.9950371902
#   w=1:   1/sqrt(2)    = 0.7071067812
#   w=10:  1/sqrt(101)  = 0.0995037190
LAG_MAG = np.array([0.9950371902, 0.7071067812, 0.0995037190])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def lag(name="lag"):
    return control.tf([1], [1, 1], name=name)


def constant_frd(matrix, omega=W):
    matrix = np.asarray(matrix, dtype=complex)
    data = np.repeat(matrix[:, :, np.newaxis], len(omega), axis=2)
    return control.frd(data, omega)


def sorted_curves(lines):
    """Return the y data of the lines, one row per line, largest first."""
    curves = np.array([line.get_ydata() for line in lines], dtype=float)
    return curves[np.argsort(-curves[:, 0])]


def title_texts(cplt):
    texts = [ax.get_title(loc=loc)
             for ax in cplt.figure.axes for loc in ("left", "center", "right")]
    texts += [t.get_text() for t in cplt.figure.texts]
    if cplt.figure._suptitle is not None:
        texts.append(cplt.figure._suptitle.get_text())
    return " ".join(texts)


def test_return_object_structure():
    cplt = singular_values_plot([lag()], W)
    assert len(cplt.lines) == 1
    assert all(isinstance(line, Line2D) for line in cplt.lines[0])
    assert cplt.axes.ndim == 2
    assert cplt.axes.shape == (1, 1)
    assert cplt.figure is cplt.axes[0, 0].figure


def test_siso_values_and_frequencies():
    cplt = singular_values_plot([lag()], W)
    assert len(cplt.lines[0]) == 1
    line = cplt.lines[0][0]
    np.testing.assert_allclose(line.get_xdata(), W)  # rad/s, as given
    np.testing.assert_allclose(line.get_ydata(), LAG_MAG)


@pytest.mark.parametrize("matrix, expected", [
    # diagonal: singular values are the absolute diagonal entries
    ([[3, 0], [0, -4]], [4.0, 3.0]),
    # M^H M = diag(25, 4) -> sqrt -> 5, 2
    ([[0, 2j], [5, 0]], [5.0, 2.0]),
    # M^T M = [[1,1],[1,2]], eigenvalues (3 +/- sqrt 5)/2
    # sqrt -> (sqrt 5 +/- 1)/2 = 1.6180339887, 0.6180339887
    ([[1, 1], [0, 1]], [1.6180339887, 0.6180339887]),
    # M M^H = diag(9, 4) -> 3, 2
    ([[3, 0, 0], [0, 0, 2]], [3.0, 2.0]),
    # 1x2: sqrt(3^2 + 4^2) = 5
    ([[3, 4]], [5.0]),
    # 2x1: sqrt(6^2 + 8^2) = 10
    ([[6], [8j]], [10.0]),
])
def test_matrix_singular_values(matrix, expected):
    cplt = singular_values_plot([constant_frd(matrix)])
    curves = sorted_curves(cplt.lines[0])
    assert curves.shape == (len(expected), len(W))
    for curve, value in zip(curves, expected):
        np.testing.assert_allclose(curve, value)


def test_frd_data_uses_its_own_frequencies():
    omega = np.array([0.5, 2.0, 7.0, 20.0])
    data = control.frd(np.array([1, -2, 3j, 3 + 4j]), omega)
    cplt = singular_values_plot([data])
    line = cplt.lines[0][0]
    np.testing.assert_allclose(line.get_xdata(), omega)
    # |1|, |-2|, |3j|, |3+4j| = 1, 2, 3, 5
    np.testing.assert_allclose(line.get_ydata(), [1, 2, 3, 5])


def test_omega_num_ignored_for_frequency_response_data():
    cplt = singular_values_plot([constant_frd([[2]])], omega_num=50)
    assert len(cplt.lines[0][0].get_xdata()) == len(W)  # 3 data points


def test_db_true():
    cplt = singular_values_plot([constant_frd([[10, 0], [0, 0.1]])], dB=True)
    curves = sorted_curves(cplt.lines[0])
    np.testing.assert_allclose(curves[0], 20.0)   # 20 log10(10)
    np.testing.assert_allclose(curves[1], -20.0)  # 20 log10(0.1)


def test_hz_true_converts_frequency_axis():
    cplt = singular_values_plot([lag()], W, Hz=True)
    line = cplt.lines[0][0]
    # f = w / (2 pi)
    np.testing.assert_allclose(line.get_xdata(), W / (2 * np.pi))
    np.testing.assert_allclose(line.get_ydata(), LAG_MAG)


def test_omega_limits_and_omega_num():
    cplt = singular_values_plot(
        [lag()], omega_limits=[0.1, 100], omega_num=25)
    x = np.asarray(cplt.lines[0][0].get_xdata())
    assert len(x) == 25
    np.testing.assert_allclose([x.min(), x.max()], [0.1, 100])
    np.testing.assert_allclose(
        cplt.lines[0][0].get_ydata(), 1 / np.sqrt(1 + x**2))


def test_omega_limits_in_hz():
    cplt = singular_values_plot(
        [lag()], omega_limits=[1, 10], omega_num=15, Hz=True)
    f = np.asarray(cplt.lines[0][0].get_xdata())
    np.testing.assert_allclose([f.min(), f.max()], [1, 10])  # Hz
    # w = 2 pi f
    np.testing.assert_allclose(
        cplt.lines[0][0].get_ydata(), 1 / np.sqrt(1 + (2 * np.pi * f)**2))


def test_two_element_omega_list_sets_limits():
    cplt = singular_values_plot([lag()], [0.1, 100], omega_num=30)
    x = np.asarray(cplt.lines[0][0].get_xdata())
    assert len(x) == 30
    np.testing.assert_allclose([x.min(), x.max()], [0.1, 100])


def test_multiple_systems_have_different_colors():
    cplt = singular_values_plot(
        [constant_frd([[2]]), constant_frd([[7]])])
    assert len(cplt.lines) == 2
    np.testing.assert_allclose(cplt.lines[0][0].get_ydata(), 2)
    np.testing.assert_allclose(cplt.lines[1][0].get_ydata(), 7)
    assert (to_rgba(cplt.lines[0][0].get_color())
            != to_rgba(cplt.lines[1][0].get_color()))


def test_color_keyword():
    cplt = singular_values_plot(
        [constant_frd([[3, 0], [0, 4]])], color="red")
    for line in cplt.lines[0]:
        assert to_rgba(line.get_color()) == to_rgba("red")


def test_format_string():
    cplt = singular_values_plot([lag()], None, "g--")
    line = cplt.lines[0][0]
    assert to_rgba(line.get_color()) == to_rgba("g")
    assert line.get_linestyle() == "--"


def test_line_keyword_passed_to_matplotlib():
    cplt = singular_values_plot([lag()], W, linewidth=4.5)
    assert cplt.lines[0][0].get_linewidth() == 4.5


def test_single_system_has_no_legend():
    cplt = singular_values_plot([lag()], W)
    assert cplt.axes[0, 0].get_legend() is None


def test_multiple_systems_legend_center_right():
    cplt = singular_values_plot([lag("first"), lag("second")], W)
    legend = cplt.axes[0, 0].get_legend()
    assert legend is not None
    assert legend._loc == 7  # matplotlib code for 'center right'
    assert cplt.legend[0, 0] is legend


@pytest.mark.parametrize("kwargs", [
    {"show_legend": False}, {"legend_loc": False}])
def test_legend_suppressed(kwargs):
    cplt = singular_values_plot([lag("a"), lag("b")], W, **kwargs)
    assert cplt.axes[0, 0].get_legend() is None


def test_show_legend_true_for_single_system():
    cplt = singular_values_plot([lag()], W, show_legend=True)
    assert cplt.axes[0, 0].get_legend() is not None


def test_labels_replace_generated_labels():
    cplt = singular_values_plot(
        [lag("a"), lag("b")], W, label=["alpha", "beta"])
    texts = [t.get_text() for t in cplt.axes[0, 0].get_legend().get_texts()]
    assert texts == ["alpha", "beta"]


def test_title_given():
    cplt = singular_values_plot([lag()], W, title="My chosen title")
    assert "My chosen title" in title_texts(cplt)


def test_default_title_contains_system_names():
    cplt = singular_values_plot([lag("plantA"), lag("plantB")], W)
    text = title_texts(cplt)
    assert "plantA" in text
    assert "plantB" in text


@pytest.mark.parametrize("grid", [True, False])
def test_grid(grid):
    cplt = singular_values_plot([lag()], W, grid=grid)
    cplt.figure.canvas.draw()
    ax = cplt.axes[0, 0]
    for axis in (ax.xaxis, ax.yaxis):
        assert any(g.get_visible() for g in axis.get_gridlines()) is grid


def test_explicit_ax():
    fig, axes = plt.subplots(1, 2)
    cplt = singular_values_plot([lag()], W, ax=axes[1])
    assert cplt.axes[0, 0] is axes[1]
    assert cplt.figure is fig
    assert cplt.lines[0][0] in axes[1].lines
    assert len(axes[0].lines) == 0


def test_current_single_axes_is_used():
    fig, ax = plt.subplots()
    cplt = singular_values_plot([lag()], W)
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is ax


def test_new_figure_when_current_has_several_axes():
    fig, axes = plt.subplots(1, 2)
    cplt = singular_values_plot([lag()], W)
    assert cplt.figure is not fig
    assert all(len(ax.lines) == 0 for ax in axes)


def test_plot_false_draws_nothing():
    singular_values_plot([lag()], W, plot=False)
    assert plt.get_fignums() == []


def test_plot_false_returns_three_values():
    result = singular_values_plot([lag()], W, plot=False)
    assert len(result) == 3  # documented as mag, phase, omega


def test_plot_false_magnitude_and_omega():
    result = singular_values_plot([lag()], W, plot=False)
    mag, omega = result[0], result[-1]
    np.testing.assert_allclose(np.squeeze(mag), LAG_MAG)
    np.testing.assert_allclose(omega, W)


def test_plot_false_omega_stays_in_rad_per_sec_with_hz():
    result = singular_values_plot([lag()], W, plot=False, Hz=True)
    np.testing.assert_allclose(result[-1], W)  # documented as rad/sec


def test_plot_false_multiple_systems():
    result = singular_values_plot(
        [constant_frd([[2]]), constant_frd([[7]])], plot=False)
    mag, omega = result[0], result[-1]
    assert len(mag) == 2
    assert len(omega) == 2
    np.testing.assert_allclose(np.squeeze(mag[0]), [2, 2, 2])
    np.testing.assert_allclose(np.squeeze(mag[1]), [7, 7, 7])
    for w in omega:
        np.testing.assert_allclose(w, W)


# LOOKS WRONG: legacy return values are stated as `mag`, `phase`, `omega`, I would expect only the singular values and `omega`, because singular values have no phase.
# LOOKS WRONG: a two-element `omega` is called equivalent to `omega_limits` (in Hz if Hz=True), but `omega` is documented as rad/sec and so is `Hz`'s "omega must be provided in rad/sec"; the two disagree on the unit when Hz=True.
# LOOKS WRONG: `grid` is said to draw lines on "gain and phase plots", I would expect only the singular value plot, because there is no phase plot.
# NOT SETTLED: with dB=True and `plot` given, should the returned `mag` be in dB or remain an absolute gain?
