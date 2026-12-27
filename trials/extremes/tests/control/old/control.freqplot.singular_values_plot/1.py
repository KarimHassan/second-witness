import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.text import Text

import control as ct
from control.freqplot import singular_values_plot

OMEGA = np.array([0.1, 1.0, 10.0])

# |1/(jw+1)| = 1/sqrt(1+w^2):
# 1/sqrt(1.01) = 0.995037, 1/sqrt(2) = 0.707107, 1/sqrt(101) = 0.099504
MAG1 = np.array([0.995037, 0.707107, 0.099504])

# |2/(jw+1)| = 2 * MAG1 = 1.990074, 1.414214, 0.199007
MAG2 = np.array([1.990074, 1.414214, 0.199007])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def first_order(gain=1.0, name=None):
    kwargs = {} if name is None else {"name": name}
    return ct.tf([gain], [1, 1], **kwargs)


def static_gain(D):
    return ct.ss([], [], [], D)


def sorted_y(lines):
    """Stack the y data of one system's lines, sorted at each frequency."""
    return np.sort(np.array([line.get_ydata() for line in lines]), axis=0)


def figure_strings(figure):
    return [t.get_text() for t in figure.findobj(Text)]


def test_siso_line_data_is_gain_magnitude():
    cplt = singular_values_plot(first_order(), OMEGA)
    assert len(cplt.lines) == 1
    assert len(cplt.lines[0]) == 1
    line = cplt.lines[0][0]
    np.testing.assert_allclose(line.get_xdata(), OMEGA)
    np.testing.assert_allclose(line.get_ydata(), MAG1, rtol=1e-5)


def test_return_object_axes_and_figure():
    cplt = singular_values_plot(first_order(), OMEGA)
    assert np.asarray(cplt.axes).shape == (1, 1)
    ax = cplt.axes[0, 0]
    assert ax.figure is cplt.figure
    assert cplt.lines[0][0].axes is ax


def test_mimo_dynamic_singular_values():
    # G(s) = diag(1, 2) / (s+1), so the singular values are MAG2 and MAG1
    sys = ct.ss(-np.eye(2), np.eye(2), np.diag([1.0, 2.0]), np.zeros((2, 2)))
    cplt = singular_values_plot(sys, OMEGA)
    assert len(cplt.lines[0]) == 2
    np.testing.assert_allclose(
        sorted_y(cplt.lines[0]), np.array([MAG1, MAG2]), rtol=1e-5)


def test_mimo_coupled_gain_uses_singular_values_not_entries():
    # D = [[1, 1], [0, 1]]; D^T D = [[1, 1], [1, 2]]
    # eigenvalues (3 +/- sqrt(5))/2, square roots 1.618034 and 0.618034
    cplt = singular_values_plot(static_gain([[1, 1], [0, 1]]), OMEGA)
    assert len(cplt.lines[0]) == 2
    expected = np.array([[0.618034] * 3, [1.618034] * 3])
    np.testing.assert_allclose(sorted_y(cplt.lines[0]), expected, rtol=1e-5)


def test_non_square_system_has_one_singular_value():
    # D = [[3], [4]] has one singular value sqrt(9 + 16) = 5
    cplt = singular_values_plot(static_gain([[3], [4]]), OMEGA)
    assert len(cplt.lines[0]) == 1
    np.testing.assert_allclose(cplt.lines[0][0].get_ydata(), [5, 5, 5])


def test_dB_scales_amplitude():
    # 20*log10(MAG1): -10*log10(1.01) = -0.043214,
    # -10*log10(2) = -3.010300, -10*log10(101) = -20.043214
    cplt = singular_values_plot(first_order(), OMEGA, dB=True)
    np.testing.assert_allclose(
        cplt.lines[0][0].get_ydata(),
        [-0.043214, -3.010300, -20.043214], rtol=1e-4)


def test_Hz_converts_frequency_axis_only():
    # w/(2 pi): 0.1 -> 0.0159155, 1 -> 0.159155, 10 -> 1.59155
    cplt = singular_values_plot(first_order(), OMEGA, Hz=True)
    line = cplt.lines[0][0]
    np.testing.assert_allclose(
        line.get_xdata(), [0.0159155, 0.159155, 1.59155], rtol=1e-5)
    np.testing.assert_allclose(line.get_ydata(), MAG1, rtol=1e-5)


def test_omega_limits_and_omega_num():
    cplt = singular_values_plot(
        first_order(), omega_limits=[0.5, 50], omega_num=17)
    x = cplt.lines[0][0].get_xdata()
    y = cplt.lines[0][0].get_ydata()
    assert len(x) == 17
    np.testing.assert_allclose([x.min(), x.max()], [0.5, 50])
    # |G(jw)| = 1/sqrt(1 + w^2) at each plotted frequency
    np.testing.assert_allclose(y, 1 / np.sqrt(1 + x**2))


def test_omega_limits_are_in_Hz_when_Hz_true():
    cplt = singular_values_plot(
        first_order(), omega_limits=[1, 100], omega_num=11, Hz=True)
    x = cplt.lines[0][0].get_xdata()
    y = cplt.lines[0][0].get_ydata()
    np.testing.assert_allclose([x.min(), x.max()], [1, 100])
    # x is in Hz, so w = 2 pi x
    np.testing.assert_allclose(y, 1 / np.sqrt(1 + (2 * np.pi * x)**2))


def test_two_element_omega_is_equivalent_to_omega_limits():
    a = singular_values_plot(first_order(), [0.5, 50], omega_num=13)
    xa = np.array(a.lines[0][0].get_xdata())
    plt.close("all")
    b = singular_values_plot(
        first_order(), omega_limits=[0.5, 50], omega_num=13)
    xb = np.array(b.lines[0][0].get_xdata())
    np.testing.assert_allclose(xa, xb)
    assert len(xa) == 13


def test_list_of_systems_lines_and_colors():
    cplt = singular_values_plot([first_order(1), first_order(2)], OMEGA)
    assert len(cplt.lines) == 2
    np.testing.assert_allclose(
        cplt.lines[0][0].get_ydata(), MAG1, rtol=1e-5)
    np.testing.assert_allclose(
        cplt.lines[1][0].get_ydata(), MAG2, rtol=1e-5)
    assert (to_rgba(cplt.lines[0][0].get_color())
            != to_rgba(cplt.lines[1][0].get_color()))


def test_response_data_input_ignores_omega_num():
    response = ct.singular_values_response(first_order(), OMEGA)
    cplt = singular_values_plot([response], omega_num=50)
    line = cplt.lines[0][0]
    np.testing.assert_allclose(line.get_xdata(), OMEGA)
    np.testing.assert_allclose(line.get_ydata(), MAG1, rtol=1e-5)


def test_plot_false_returns_values_without_plotting():
    result = singular_values_plot(first_order(), OMEGA, plot=False)
    assert plt.get_fignums() == []
    np.testing.assert_allclose(np.squeeze(result[0]), MAG1, rtol=1e-5)
    np.testing.assert_allclose(np.squeeze(result[-1]), OMEGA)


def test_plot_false_frequency_stays_in_rad_per_sec():
    result = singular_values_plot(first_order(), OMEGA, plot=False, Hz=True)
    np.testing.assert_allclose(np.squeeze(result[-1]), OMEGA)


def test_plot_false_multiple_systems_returns_lists():
    result = singular_values_plot(
        [first_order(1), first_order(2)], OMEGA, plot=False)
    mag, omega = result[0], result[-1]
    assert len(mag) == 2
    assert len(omega) == 2
    np.testing.assert_allclose(np.squeeze(mag[0]), MAG1, rtol=1e-5)
    np.testing.assert_allclose(np.squeeze(mag[1]), MAG2, rtol=1e-5)
    np.testing.assert_allclose(np.squeeze(omega[1]), OMEGA)


def test_format_string_and_line_keywords():
    cplt = singular_values_plot(first_order(), None, "--", linewidth=3.5)
    line = cplt.lines[0][0]
    assert line.get_linestyle() == "--"
    assert line.get_linewidth() == 3.5


def test_color_keyword():
    cplt = singular_values_plot(first_order(), OMEGA, color="red")
    assert to_rgba(cplt.lines[0][0].get_color()) == to_rgba("red")


def test_labels_replace_generated_labels():
    cplt = singular_values_plot(
        [first_order(1), first_order(2)], OMEGA, label=["alpha", "beta"])
    assert cplt.lines[0][0].get_label() == "alpha"
    assert cplt.lines[1][0].get_label() == "beta"


def test_no_legend_for_single_response():
    cplt = singular_values_plot(first_order(), OMEGA)
    assert cplt.axes[0, 0].get_legend() is None


def test_legend_for_multiple_systems():
    cplt = singular_values_plot(
        [first_order(1), first_order(2)], OMEGA, label=["alpha", "beta"])
    legend = cplt.axes[0, 0].get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["alpha", "beta"]


@pytest.mark.parametrize(
    "kwargs", [{"legend_loc": False}, {"show_legend": False}])
def test_legend_can_be_suppressed(kwargs):
    cplt = singular_values_plot(
        [first_order(1), first_order(2)], OMEGA, **kwargs)
    assert cplt.axes[0, 0].get_legend() is None


def test_show_legend_forces_legend():
    cplt = singular_values_plot(first_order(), OMEGA, show_legend=True)
    assert cplt.axes[0, 0].get_legend() is not None


@pytest.mark.parametrize("grid", [True, False])
def test_grid_keyword(grid):
    cplt = singular_values_plot(first_order(), OMEGA, grid=grid)
    cplt.figure.canvas.draw()
    ax = cplt.axes[0, 0]
    for axis in (ax.xaxis, ax.yaxis):
        visible = [t.gridline.get_visible() for t in axis.get_major_ticks()]
        assert visible
        assert all(v == grid for v in visible)


def test_explicit_title():
    cplt = singular_values_plot(first_order(), OMEGA, title="My special title")
    assert "My special title" in figure_strings(cplt.figure)


def test_default_title_contains_system_name():
    cplt = singular_values_plot(first_order(name="plantx"), OMEGA)
    assert any("plantx" in s for s in figure_strings(cplt.figure))


def test_draws_on_given_axes():
    fig, axs = plt.subplots(1, 2)
    cplt = singular_values_plot(first_order(), OMEGA, ax=axs[1])
    assert cplt.figure is fig
    assert cplt.lines[0][0].axes is axs[1]
    assert len(axs[0].get_lines()) == 0


# LOOKS WRONG: the Notes say plot=False returns `phase` in radians, I would expect only singular values and frequencies, because singular values are non-negative gains with no phase.
# LOOKS WRONG: `plot` says legacy values are returned "If given", I would expect only when plot=False as the Notes say, because "If given" also covers plot=True.
# LOOKS WRONG: `legend_loc` says there is no legend for a single response, but `show_legend` shows one for more than one line on an axis, which a single MIMO response has.
# LOOKS WRONG: `grid` refers to "gain and phase plots", I would expect only the singular value plot, because this function draws no phase.

# NOT SETTLED: must FrequencyResponseData input come from singular_values_response, or may it hold the raw response matrix whose singular values the function then computes?
# NOT SETTLED: for a MIMO system with plot=False, is `mag` the singular values or the element-wise response magnitude, and with what array layout?
