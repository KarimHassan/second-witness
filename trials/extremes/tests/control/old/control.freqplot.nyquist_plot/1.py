import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import control as ct
from matplotlib.lines import Line2D
from control.freqplot import nyquist_plot


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


W = np.linspace(0.1, 10, 60)


def first_order():
    # G(s) = 1/(s+1), |G| <= 1, so no rescaling is needed
    return ct.tf([1], [1, 1])


def flatten(entry):
    if entry is None:
        return []
    if isinstance(entry, Line2D):
        return [entry]
    return [line for item in entry for line in flatten(item)]


def points(entry):
    """Finite points of a line entry, as complex numbers."""
    out = [np.empty(0, dtype=complex)]
    for line in flatten(entry):
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        keep = np.isfinite(x) & np.isfinite(y)
        out.append(x[keep] + 1j * y[keep])
    return np.concatenate(out)


def contour_of(sys, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, contour = nyquist_plot(sys, plot=False, return_contour=True, **kwargs)
    return np.ravel(np.squeeze(np.asarray(contour)))


def assert_same_points(actual, expected, tol=1e-6):
    assert actual.size > 0
    dist = np.abs(actual[:, None] - expected[None, :])
    assert np.all(dist.min(axis=1) < tol)
    assert np.all(dist.min(axis=0) < tol)


def test_lines_shape_single_system():
    cplt = nyquist_plot(first_order(), omega=W)
    # (nsys, 4) with nsys = 1
    assert cplt.lines.shape == (1, 4)


def test_lines_shape_two_systems():
    cplt = nyquist_plot([first_order(), ct.tf([2], [1, 3])], omega=W)
    # (nsys, 4) with nsys = 2
    assert cplt.lines.shape == (2, 4)


def test_lines_elements_are_line2d():
    cplt = nyquist_plot(first_order(), omega=W)
    assert isinstance(cplt.lines[0, 0], Line2D)


def test_axes_and_figure():
    cplt = nyquist_plot(first_order(), omega=W)
    # one Nyquist subplot, 2D array
    assert cplt.axes.shape == (1, 1)
    assert cplt.axes[0, 0].figure is cplt.figure


def test_given_axes_is_used():
    fig, ax = plt.subplots()
    cplt = nyquist_plot(first_order(), omega=W, ax=ax)
    assert cplt.axes[0, 0] is ax
    assert cplt.figure is fig


def test_primary_curve_values():
    cplt = nyquist_plot(first_order(), omega=W)
    # G(jw) = 1/(1 + jw)
    expected = 1 / (1 + 1j * W)
    assert_same_points(points(cplt.lines[0, 0]), expected)


def test_mirror_curve_is_conjugate():
    cplt = nyquist_plot(first_order(), omega=W)
    # G(-jw) = 1/(1 - jw)
    expected = 1 / (1 - 1j * W)
    assert_same_points(points(cplt.lines[0, 2]), expected)


def test_no_scaled_portion_for_small_gain():
    cplt = nyquist_plot(first_order(), omega=W)
    # max |G| <= 1 < 0.15 * 20 = 3
    assert points(cplt.lines[0, 1]).size == 0
    assert points(cplt.lines[0, 3]).size == 0


def test_response_data_input():
    response = ct.nyquist_response(first_order(), omega=W)
    cplt = nyquist_plot(response)
    assert_same_points(points(cplt.lines[0, 0]), 1 / (1 + 1j * W))


def test_discrete_time_values():
    # z = exp(j w 0.1), w < pi/0.1 = 31.4
    w = np.linspace(0.1, 30, 80)
    cplt = nyquist_plot(ct.tf([0.5], [1, -0.5], 0.1), omega=w)
    # G(z) = 0.5/(z - 0.5)
    expected = 0.5 / (np.exp(1j * w * 0.1) - 0.5)
    assert_same_points(points(cplt.lines[0, 0]), expected)


def test_discrete_unspecified_timebase_uses_dt_one():
    w = np.linspace(0.1, 3, 50)
    cplt = nyquist_plot(ct.tf([0.5], [1, -0.5], True), omega=w)
    # dt = 1: G = 0.5/(exp(jw) - 0.5)
    expected = 0.5 / (np.exp(1j * w) - 0.5)
    assert_same_points(points(cplt.lines[0, 0]), expected)


@pytest.mark.parametrize("max_mag", [20, 5])
def test_curve_magnitude_is_restricted(max_mag):
    kwargs = {} if max_mag == 20 else {"max_curve_magnitude": max_mag}
    # |G(jw)| = 100/sqrt(1 + w^2) exceeds max_mag at low frequency
    cplt = nyquist_plot(
        ct.tf([100], [1, 1]), omega=np.logspace(-2, 3, 300), **kwargs)
    everything = np.concatenate([points(cplt.lines[0, i]) for i in range(4)])
    # default offset 0.02: max_mag * (1 + 0.02)
    assert np.abs(everything).max() <= max_mag * 1.02 + 1e-6
    assert points(cplt.lines[0, 1]).size > 0
    assert points(cplt.lines[0, 3]).size > 0


def test_default_line_styles():
    cplt = nyquist_plot(
        ct.tf([100], [1, 1]), omega=np.logspace(-2, 3, 300))
    # primary ['-', '-.'], mirror ['--', ':']
    for index, style in enumerate(["-", "-.", "--", ":"]):
        lines = flatten(cplt.lines[0, index])
        assert lines
        assert all(line.get_linestyle() == style for line in lines)


def test_custom_line_styles():
    cplt = nyquist_plot(
        ct.tf([100], [1, 1]), omega=np.logspace(-2, 3, 300),
        primary_style=[":", "--"], mirror_style=["-.", "-"])
    for index, style in enumerate([":", "--", "-.", "-"]):
        lines = flatten(cplt.lines[0, index])
        assert lines
        assert all(line.get_linestyle() == style for line in lines)


def test_mirror_style_false_omits_mirror():
    cplt = nyquist_plot(first_order(), omega=W, mirror_style=False)
    assert points(cplt.lines[0, 2]).size == 0
    assert points(cplt.lines[0, 3]).size == 0


def test_line_keywords_are_passed():
    cplt = nyquist_plot(first_order(), omega=W, linewidth=3.5)
    lines = flatten(cplt.lines[0, 0])
    assert lines
    assert all(line.get_linewidth() == 3.5 for line in lines)


def test_contour_is_imaginary_axis():
    contour = contour_of(first_order(), omega=W)
    # no poles near the axis, so s = jw
    np.testing.assert_allclose(contour, 1j * W)


def test_two_element_omega_sets_limits():
    contour = contour_of(first_order(), omega=[0.1, 10])
    np.testing.assert_allclose(contour.imag.min(), 0.1)
    np.testing.assert_allclose(contour.imag.max(), 10)
    assert contour.size > 2


def test_omega_limits_and_num():
    contour = contour_of(first_order(), omega_limits=[0.5, 5], omega_num=37)
    assert contour.size == 37
    np.testing.assert_allclose(contour.imag.min(), 0.5)
    np.testing.assert_allclose(contour.imag.max(), 5)


@pytest.mark.parametrize("gain, encirclements", [
    # s^3 + 6s^2 + 11s + 6 + K is stable iff K < 6*11 - 6 = 60
    (10, 0),    # Z = 0, P = 0
    (100, 2),   # Z = 2, P = 0
])
def test_encirclement_count_third_order(gain, encirclements):
    sys = ct.zpk([], [-1, -2, -3], gain=gain)
    count, _ = nyquist_plot(sys, plot=False, return_contour=True)
    assert abs(np.squeeze(count)) == encirclements


def test_encirclement_count_unstable_open_loop():
    # L = 2/(s-1): P = 1, closed loop s + 1 gives Z = 0, so |N| = 1
    count, _ = nyquist_plot(
        ct.tf([2], [1, -1]), plot=False, return_contour=True)
    assert abs(np.squeeze(count)) == 1


def test_plot_false_draws_nothing():
    nyquist_plot(first_order(), plot=False, return_contour=True)
    assert all(
        not ax.lines for num in plt.get_fignums()
        for ax in plt.figure(num).axes)


@pytest.mark.parametrize("direction, sign", [("right", 1), ("left", -1)])
def test_indentation_around_origin_pole(direction, sign):
    contour = contour_of(
        ct.tf([1], [1, 1, 0]), omega=np.linspace(0.001, 10, 200),
        indent_radius=0.1, indent_direction=direction)
    real = sign * contour.real
    assert np.all(real >= -1e-12)
    assert real.max() > 0
    assert real.max() <= 0.1 + 1e-9
    # the contour stays at least indent_radius from the pole at s = 0
    assert np.abs(contour).min() >= 0.1 * (1 - 1e-6)


def test_indent_direction_none():
    contour = contour_of(
        ct.tf([1], [1, 1, 0]), omega=np.linspace(0.01, 10, 200),
        indent_radius=0.1, indent_direction="none")
    np.testing.assert_allclose(contour.real, 0, atol=1e-12)


@pytest.mark.parametrize("pole, sign", [(-0.01, 1), (0.01, -1)])
def test_indentation_near_axis_pole(pole, sign):
    # right of a stable pole, left of an unstable pole
    sys = ct.tf([1], np.polymul([1, -pole], [1, 1]))
    contour = contour_of(
        sys, omega=np.linspace(0, 1, 101), indent_radius=0.1)
    real = sign * contour.real
    assert np.all(real >= -1e-12)
    assert real.max() > 0


def test_label_freq_adds_text():
    cplt = nyquist_plot(first_order(), omega=W)
    assert len(cplt.axes[0, 0].texts) == 0
    plt.close("all")
    cplt = nyquist_plot(first_order(), omega=W, label_freq=10)
    assert len(cplt.axes[0, 0].texts) > 0


def test_single_system_has_no_legend():
    cplt = nyquist_plot(first_order(), omega=W)
    assert cplt.axes[0, 0].get_legend() is None


def test_custom_labels_in_legend():
    cplt = nyquist_plot(
        [first_order(), ct.tf([2], [1, 3])], omega=W,
        label=["alpha", "beta"])
    legend = cplt.axes[0, 0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ["alpha", "beta"]


def test_legend_suppressed():
    cplt = nyquist_plot(
        [first_order(), ct.tf([2], [1, 3])], omega=W, legend_loc=False)
    assert cplt.axes[0, 0].get_legend() is None


def test_custom_title():
    cplt = nyquist_plot(first_order(), omega=W, title="My title")
    titles = [cplt.figure.get_suptitle(), cplt.axes[0, 0].get_title()]
    assert "My title" in titles


def test_default_title_has_system_name():
    sys = ct.tf([1], [1, 1], name="plantx")
    cplt = nyquist_plot(sys, omega=W)
    title = cplt.figure.get_suptitle() + cplt.axes[0, 0].get_title()
    assert "plantx" in title


def test_start_marker():
    cplt = nyquist_plot(first_order(), omega=W, start_marker="x")
    marked = [
        line for line in cplt.axes[0, 0].lines if line.get_marker() == "x"]
    assert marked
    # start point G(j0.1) = 1/(1 + 0.1j)
    z = points(marked)
    assert np.abs(z - 1 / (1 + 0.1j)).min() < 1e-6


def test_unit_circle():
    cplt = nyquist_plot(first_order(), omega=W, unit_circle=True)
    assert any(
        points(line).size > 10 and np.allclose(np.abs(points(line)), 1)
        for line in cplt.axes[0, 0].lines)


@pytest.mark.parametrize("keyword", ["mt_circles", "ms_circles"])
def test_sensitivity_circles_are_drawn(keyword):
    cplt = nyquist_plot(first_order(), omega=W)
    before = len(cplt.axes[0, 0].get_children())
    plt.close("all")
    cplt = nyquist_plot(first_order(), omega=W, **{keyword: [2.0]})
    assert len(cplt.axes[0, 0].get_children()) > before


# LOOKS WRONG: mt_circles are for sensitivity and ms_circles for complementary sensitivity, expected the reverse, since Ms conventionally denotes sensitivity and Mt complementary sensitivity.
# LOOKS WRONG: `plot` says giving it returns (counts, contours), expected contours only when return_contour=True, since `return_contour` says that flag is what requests them.
# LOOKS WRONG: max_curve_offset is set by config.defaults['nyquist.max_curve_magnitude'], expected 'nyquist.max_curve_offset', since the former is the magnitude limit.
# LOOKS WRONG: the primary_style default is set by config.defaults['nyquist.mirror_style'], expected 'nyquist.primary_style', since mirror_style has a different default.
# LOOKS WRONG: omega_limits are in Hz if Hz=True, expected Hz to be documented or the clause removed, since the signature and parameter list have no Hz.
# NOT SETTLED: the sign of the encirclement count is not stated; is a clockwise encirclement of -1 counted as positive or negative?
