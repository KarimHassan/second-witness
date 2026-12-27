import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import control as ct
from control.freqplot import bode_plot

W = np.array([0.1, 1.0, 10.0])


@pytest.fixture(autouse=True)
def clean_state():
    plt.close("all")
    ct.reset_defaults()
    yield
    plt.close("all")
    ct.reset_defaults()


def lag():
    return ct.tf([1], [1, 1])


def mimo():
    # H[i][j] = k_ij / (s + 1), with k = [[1, 2], [3, 4]]
    return ct.tf(
        [[[1], [2]], [[3], [4]]],
        [[[1, 1], [1, 1]], [[1, 1], [1, 1]]])


def xy(cplt, row, col=0, index=0):
    line = cplt.lines[row, col][index]
    return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


def test_siso_return_structure():
    cplt = bode_plot(lag(), W)
    # one output, one input: magnitude row and phase row -> (2, 1)
    assert cplt.axes.shape == (2, 1)
    assert cplt.lines.shape == (2, 1)
    assert len(cplt.lines[0, 0]) == 1
    assert len(cplt.lines[1, 0]) == 1
    assert isinstance(cplt.lines[0, 0][0], matplotlib.lines.Line2D)
    assert isinstance(cplt.figure, matplotlib.figure.Figure)
    assert all(a.figure is cplt.figure for a in cplt.axes.flat)


def test_default_magnitude_is_absolute_and_frequency_in_rad():
    x, y = xy(bode_plot(lag(), W), 0)
    np.testing.assert_allclose(x, W)
    # |1/(1+jw)| = 1/sqrt(1+w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    np.testing.assert_allclose(y, [0.99503719, 0.70710678, 0.09950372])


def test_default_phase_is_degrees():
    x, y = xy(bode_plot(lag(), W), 1)
    np.testing.assert_allclose(x, W)
    # -atan(w): -atan(0.1), -atan(1), -atan(10)
    np.testing.assert_allclose(y, [-5.71059314, -45.0, -84.28940686])


def test_phase_in_radians():
    _, y = xy(bode_plot(lag(), W, deg=False), 1)
    # -atan(w) in radians
    np.testing.assert_allclose(y, [-0.09966865, -0.78539816, -1.47112767])


def test_magnitude_in_db():
    _, y = xy(bode_plot(lag(), W, dB=True), 0)
    # 20 log10|H| = -10 log10(1+w^2): 1.01, 2, 101
    np.testing.assert_allclose(y, [-0.04321374, -3.01029996, -20.04321374])


def test_hz_converts_frequency_axis_only():
    cplt = bode_plot(lag(), W, Hz=True)
    x, y = xy(cplt, 0)
    # f = w / (2 pi)
    np.testing.assert_allclose(x, [0.01591549, 0.15915494, 1.59154943])
    # response is still evaluated at w rad/s
    np.testing.assert_allclose(y, [0.99503719, 0.70710678, 0.09950372])


def test_documented_example():
    G = ct.ss([[-1, -2], [3, -4]], [[5], [7]], [[6, 8]], [[9]])
    cplt = bode_plot(G, W)
    # det(sI-A) = s^2+5s+10; C adj(sI-A) B = 86s+212
    # H = 9 + (86s+212)/(s^2+5s+10) = (9s^2+131s+302)/(s^2+5s+10)
    s = 1j * W
    H = (9 * s**2 + 131 * s + 302) / (s**2 + 5 * s + 10)
    np.testing.assert_allclose(xy(cplt, 0)[1], np.abs(H))
    np.testing.assert_allclose(xy(cplt, 1)[1], np.degrees(np.angle(H)))


@pytest.mark.parametrize("limits_kw", ["omega_limits", "omega"])
def test_omega_limits_and_two_element_list(limits_kw):
    cplt = bode_plot(lag(), **{limits_kw: [0.2, 20]}, omega_num=37)
    x, y = xy(cplt, 0)
    assert len(x) == 37
    assert x[0] == pytest.approx(0.2)
    assert x[-1] == pytest.approx(20)
    np.testing.assert_allclose(y, 1 / np.sqrt(1 + x**2))


def test_omega_limits_are_in_hz_when_hz():
    cplt = bode_plot(lag(), omega_limits=[0.2, 20], Hz=True)
    x, y = xy(cplt, 0)
    assert x[0] == pytest.approx(0.2)
    assert x[-1] == pytest.approx(20)
    # w = 2 pi f
    np.testing.assert_allclose(y, 1 / np.sqrt(1 + (2 * np.pi * x)**2))


def test_phase_unwrapped_by_default():
    omega = np.logspace(-2, 2, 200)
    _, y = xy(bode_plot(ct.tf([1], [1, 3, 3, 1]), omega), 1)
    # three identical poles: -3 atan(w), reaching nearly -270
    np.testing.assert_allclose(y, -3 * np.degrees(np.arctan(omega)))


def test_wrap_phase_true():
    omega = np.logspace(-2, 2, 200)
    _, y = xy(bode_plot(ct.tf([1], [1, 3, 3, 1]), omega, wrap_phase=True), 1)
    raw = -3 * np.degrees(np.arctan(omega))
    # map into [-180, 180): ((p + 180) mod 360) - 180
    np.testing.assert_allclose(y, (raw + 180) % 360 - 180)


@pytest.mark.parametrize("num, den, expected", [
    # 1/s: -90 is closer to -180 than -450
    ([1], [1, 0], -90.0),
    # s: +90 - 360 = -270 is closer to -180 than +90
    ([1, 0], [1], -270.0),
])
def test_default_initial_phase(num, den, expected):
    _, y = xy(bode_plot(ct.tf(num, den), W), 1)
    np.testing.assert_allclose(y, expected)


def test_default_initial_phase_negative_gain():
    _, y = xy(bode_plot(ct.tf([-1], [1, 1]), W), 1)
    # at w=0.1: 180 - 5.71 = 174.29; closest to -180 is 174.29 - 360
    # so the curve is -180 - atan(w)
    np.testing.assert_allclose(y, [-185.71059314, -225.0, -264.28940686])


def test_initial_phase_specified_degrees():
    _, y = xy(bode_plot(lag(), W, initial_phase=360), 1)
    # -atan(w) + 360
    np.testing.assert_allclose(y, [354.28940686, 315.0, 275.71059314])


def test_initial_phase_specified_radians():
    _, y = xy(bode_plot(lag(), W, deg=False, initial_phase=2 * np.pi), 1)
    # -atan(w) + 2 pi
    np.testing.assert_allclose(y, 2 * np.pi - np.arctan(W))


@pytest.mark.parametrize("dt, expected_dt", [(0.1, 0.1), (True, 1.0)])
def test_discrete_time_on_unit_circle(dt, expected_dt):
    omega = np.array([0.5, 1.0, 2.0])
    cplt = bode_plot(ct.tf([1], [1, -0.5], dt), omega)
    # H = 1/(z - 0.5), z = exp(j w dt)
    H = 1 / (np.exp(1j * omega * expected_dt) - 0.5)
    np.testing.assert_allclose(xy(cplt, 0)[0], omega)
    np.testing.assert_allclose(xy(cplt, 0)[1], np.abs(H))
    np.testing.assert_allclose(xy(cplt, 1)[1], np.degrees(np.angle(H)))


def test_frequency_response_data_input():
    H = 1 / (1 + 1j * W)
    cplt = bode_plot(ct.frd(H, W))
    np.testing.assert_allclose(xy(cplt, 0)[0], W)
    np.testing.assert_allclose(xy(cplt, 0)[1], np.abs(H))
    np.testing.assert_allclose(xy(cplt, 1)[1], np.degrees(np.angle(H)))


def test_list_of_systems_with_labels_and_legend():
    cplt = bode_plot(
        [lag(), ct.tf([2], [1, 1])], W, label=["first", "second"])
    assert len(cplt.lines[0, 0]) == 2
    assert [ln.get_label() for ln in cplt.lines[0, 0]] == ["first", "second"]
    # gain 2 doubles the magnitude
    np.testing.assert_allclose(
        xy(cplt, 0, index=1)[1], 2 * xy(cplt, 0, index=0)[1])
    assert any(a.get_legend() is not None for a in cplt.axes.flat)


def test_single_system_has_no_legend():
    cplt = bode_plot(lag(), W)
    assert all(a.get_legend() is None for a in cplt.axes.flat)


def test_show_legend_false():
    cplt = bode_plot([lag(), ct.tf([2], [1, 1])], W, show_legend=False)
    assert all(a.get_legend() is None for a in cplt.axes.flat)


@pytest.mark.parametrize("kwargs, shape, count", [
    ({}, (4, 2), 1),
    ({"overlay_outputs": True}, (2, 2), 2),
    ({"overlay_inputs": True}, (4, 1), 2),
    ({"overlay_outputs": True, "overlay_inputs": True}, (2, 1), 4),
])
def test_mimo_shapes_and_overlays(kwargs, shape, count):
    cplt = bode_plot(mimo(), W, **kwargs)
    assert cplt.axes.shape == shape
    assert cplt.lines.shape == shape
    assert all(len(lines) == count for lines in cplt.lines.flat)
    # every gain k = 1..4 appears once as a magnitude curve k/sqrt(1+w^2)
    base = 1 / np.sqrt(1 + W**2)
    gains = []
    for lines in cplt.lines.flat:
        for line in lines:
            ratio = np.asarray(line.get_ydata()) / base
            if np.allclose(ratio, ratio[0]) and ratio[0] > 0:
                gains.append(round(float(ratio[0]), 6))
    assert sorted(gains) == [1, 2, 3, 4]


def test_plot_magnitude_false():
    cplt = bode_plot(lag(), W, plot_magnitude=False)
    assert cplt.lines.shape == (1, 1)
    # phase only: -atan(w)
    np.testing.assert_allclose(
        xy(cplt, 0)[1], [-5.71059314, -45.0, -84.28940686])


def test_plot_phase_false():
    cplt = bode_plot(lag(), W, plot_phase=False)
    assert cplt.lines.shape == (1, 1)
    # magnitude only: 1/sqrt(1+w^2)
    np.testing.assert_allclose(
        xy(cplt, 0)[1], [0.99503719, 0.70710678, 0.09950372])


def test_format_string_and_line_keywords():
    cplt = bode_plot(lag(), W, "r--", linewidth=3)
    for lines in cplt.lines.flat:
        assert matplotlib.colors.same_color(lines[0].get_color(), "r")
        assert lines[0].get_linestyle() == "--"
        assert lines[0].get_linewidth() == 3


def test_user_supplied_axes():
    fig, ax = plt.subplots(2, 1, squeeze=False)
    cplt = bode_plot(lag(), W, ax=ax)
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is ax[0, 0]
    assert cplt.axes[1, 0] is ax[1, 0]


def test_title_and_axis_labels():
    cplt = bode_plot(
        lag(), W, title="My title", magnitude_label="Gain here",
        phase_label="Angle here", freq_label="Freq here")
    assert "My title" in [t.get_text() for t in cplt.figure.texts]
    assert "Gain here" in cplt.axes[0, 0].get_ylabel()
    assert "Angle here" in cplt.axes[1, 0].get_ylabel()
    assert "Freq here" in cplt.axes[1, 0].get_xlabel()


@pytest.mark.parametrize("grid", [True, False])
def test_grid_keyword(grid):
    cplt = bode_plot(lag(), W, grid=grid)
    cplt.figure.canvas.draw()
    for a in cplt.axes.flat:
        assert any(g.get_visible() for g in a.xaxis.get_gridlines()) is grid


def test_display_margins_adds_lines():
    sys = ct.tf([4], [1, 3, 3, 1])
    omega = np.logspace(-2, 2, 200)
    plain = bode_plot(sys, omega)
    plain_count = sum(len(a.get_lines()) for a in plain.axes.flat)
    plt.close("all")
    marked = bode_plot(sys, omega, display_margins=True)
    assert sum(len(a.get_lines()) for a in marked.axes.flat) > plain_count


def test_plot_false_returns_values_without_figure():
    result = bode_plot(lag(), W, plot=False)
    assert len(result) == 3
    mag, _, omega = result
    np.testing.assert_allclose(np.squeeze(omega), W)
    # 1/sqrt(1+w^2)
    np.testing.assert_allclose(
        np.squeeze(mag), [0.99503719, 0.70710678, 0.09950372])
    assert plt.get_fignums() == []


def test_plot_true_returns_legacy_values_with_warning():
    with pytest.warns(Warning):
        result = bode_plot(lag(), W, plot=True)
    assert len(result) == 3
    mag, _, omega = result
    np.testing.assert_allclose(np.squeeze(omega), W)
    # 1/sqrt(1+w^2)
    np.testing.assert_allclose(
        np.squeeze(mag), [0.99503719, 0.70710678, 0.09950372])
    assert plt.get_fignums() != []


# LOOKS WRONG: `omega` and `omega_limits` are "Ignored if `data` is not a list of systems", I would expect them to apply to a single LTI system too, since `data` may be one and only FRD data has fixed frequencies.
# LOOKS WRONG: unwrapped phase is "continuously increasing or decreasing", I would expect only "continuous", since systems with both poles and zeros can have non-monotonic phase.
# LOOKS WRONG: Bode defaults are reset with "module name 'bode'", I would expect 'freqplot', since every default cited in the same docstring is `config.defaults['freqplot.<name>']`.
# NOT SETTLED: a float `wrap_phase` has no stated unit; is it in degrees or radians when `deg=False`?
# NOT SETTLED: the legacy (mag, phase, omega) return has no stated units; is phase in radians or degrees, and do `deg`, `dB` and `Hz` change the returned values?
