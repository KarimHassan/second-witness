import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import control as ct
from control.freqplot import bode_plot

OMEGA = np.array([0.1, 1.0, 10.0])
# |1/(1+jw)| = 1/sqrt(1 + w^2)
LAG_MAG = np.array([
    0.9950372,  # 1/sqrt(1.01)
    0.7071068,  # 1/sqrt(2)
    0.0995037,  # 1/sqrt(101)
])
# angle 1/(1+jw) = -atan(w), in degrees
LAG_PHASE = np.array([
    -5.710593,  # -atan(0.1)
    -45.0,      # -atan(1)
    -84.289407, # -atan(10)
])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def lag():
    return ct.tf([1], [1, 1])


def triple_lag():
    return ct.tf([1], [1, 3, 3, 1])


def xy(cplt, row, col=0, k=0):
    line = cplt.lines[row, col][k]
    return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


def test_siso_return_object_shapes():
    cplt = bode_plot(lag(), OMEGA)
    assert cplt.lines.shape == (2, 1)
    assert cplt.axes.shape == (2, 1)
    assert isinstance(cplt.figure, matplotlib.figure.Figure)
    for row in range(2):
        assert len(cplt.lines[row, 0]) == 1
        assert isinstance(cplt.lines[row, 0][0], matplotlib.lines.Line2D)
        assert cplt.axes[row, 0].figure is cplt.figure


def test_default_data_is_absolute_magnitude_degrees_and_rad_per_sec():
    cplt = bode_plot(lag(), OMEGA)
    x_mag, mag = xy(cplt, 0)
    x_phase, phase = xy(cplt, 1)
    np.testing.assert_allclose(x_mag, OMEGA)
    np.testing.assert_allclose(x_phase, OMEGA)
    np.testing.assert_allclose(mag, LAG_MAG, rtol=1e-5)
    np.testing.assert_allclose(phase, LAG_PHASE, rtol=1e-5)


def test_dB_true():
    cplt = bode_plot(lag(), OMEGA, dB=True)
    expected = [
        -0.0432137,  # -10*log10(1.01)
        -3.0103,     # -10*log10(2)
        -20.043214,  # -10*log10(101)
    ]
    np.testing.assert_allclose(xy(cplt, 0)[1], expected, rtol=1e-5)


def test_deg_false_gives_radians():
    cplt = bode_plot(lag(), OMEGA, deg=False)
    expected = [
        -0.0996687,  # -atan(0.1)
        -0.7853982,  # -pi/4
        -1.4711277,  # -atan(10)
    ]
    np.testing.assert_allclose(xy(cplt, 1)[1], expected, rtol=1e-5)


def test_Hz_true_scales_frequency_only():
    cplt = bode_plot(lag(), OMEGA, Hz=True)
    x, mag = xy(cplt, 0)
    # f = w/(2 pi)
    np.testing.assert_allclose(x, [0.0159155, 0.1591549, 1.5915494], rtol=1e-5)
    np.testing.assert_allclose(mag, LAG_MAG, rtol=1e-5)


def test_phase_is_unwrapped_by_default():
    cplt = bode_plot(triple_lag(), OMEGA)
    expected = [
        -17.131780,   # 3 * -5.710593
        -135.0,       # 3 * -45
        -252.868220,  # 3 * -84.289407
    ]
    np.testing.assert_allclose(xy(cplt, 1)[1], expected, rtol=1e-5)


def test_wrap_phase_true():
    cplt = bode_plot(triple_lag(), OMEGA, wrap_phase=True)
    expected = [
        -17.131780,  # already in [-180, 180)
        -135.0,      # already in [-180, 180)
        107.131780,  # -252.868220 + 360
    ]
    np.testing.assert_allclose(xy(cplt, 1)[1], expected, rtol=1e-5)


def test_wrap_phase_float_threshold():
    cplt = bode_plot(triple_lag(), OMEGA, wrap_phase=-90.0)
    expected = [
        -17.131780,  # above -90
        225.0,       # -135 + 360
        107.131780,  # -252.868220 + 360
    ]
    np.testing.assert_allclose(xy(cplt, 1)[1], expected, rtol=1e-5)


def test_initial_phase_degrees():
    cplt = bode_plot(lag(), OMEGA, initial_phase=360)
    expected = [
        354.289407,  # -5.710593 + 360
        315.0,       # -45 + 360
        275.710593,  # -84.289407 + 360
    ]
    np.testing.assert_allclose(xy(cplt, 1)[1], expected, rtol=1e-5)


def test_initial_phase_radians():
    cplt = bode_plot(lag(), OMEGA, deg=False, initial_phase=2 * np.pi)
    expected = [
        6.1835166,  # 2 pi - 0.0996687
        5.4977871,  # 2 pi - 0.7853982
        4.8120576,  # 2 pi - 1.4711277
    ]
    np.testing.assert_allclose(xy(cplt, 1)[1], expected, rtol=1e-5)


def test_frequency_response_data_input():
    frd = ct.frd(np.array([-1j, -1 + 0j, 0.5j]), OMEGA)
    cplt = bode_plot(frd)
    x, mag = xy(cplt, 0)
    np.testing.assert_allclose(x, OMEGA)
    np.testing.assert_allclose(mag, [1.0, 1.0, 0.5])  # |H|
    # angles -90, -180, then +90 unwrapped to 90 - 360 = -270
    np.testing.assert_allclose(xy(cplt, 1)[1], [-90.0, -180.0, -270.0])


@pytest.mark.parametrize("dt, timebase", [(0.1, 0.1), (True, 1.0)])
def test_discrete_time_uses_unit_circle(dt, timebase):
    omega = np.array([0.1, 1.0, 2.0])
    cplt = bode_plot(ct.tf([1], [1, -0.5], dt), omega)
    # H = 1/(z - 0.5), z = exp(j w dt); dt=True means dt = 1
    H = 1 / (np.exp(1j * omega * timebase) - 0.5)
    x, mag = xy(cplt, 0)
    np.testing.assert_allclose(x, omega)
    np.testing.assert_allclose(mag, np.abs(H), rtol=1e-6)
    np.testing.assert_allclose(xy(cplt, 1)[1], np.degrees(np.angle(H)),
                               rtol=1e-6)


def test_omega_limits_and_omega_num():
    cplt = bode_plot(lag(), omega_limits=[0.5, 50], omega_num=37)
    x, mag = xy(cplt, 0)
    assert len(x) == 37
    np.testing.assert_allclose([x[0], x[-1]], [0.5, 50])
    np.testing.assert_allclose(mag, 1 / np.sqrt(1 + x**2))  # |1/(1+jw)|


def test_two_element_omega_list_is_limits():
    cplt = bode_plot(lag(), [0.5, 50], omega_num=21)
    x = xy(cplt, 0)[0]
    assert len(x) == 21
    np.testing.assert_allclose([x[0], x[-1]], [0.5, 50])


def test_omega_limits_are_in_Hz_when_Hz_true():
    cplt = bode_plot(lag(), omega_limits=[0.5, 50], omega_num=21, Hz=True)
    f, mag = xy(cplt, 0)
    np.testing.assert_allclose([f[0], f[-1]], [0.5, 50])
    # w = 2 pi f
    np.testing.assert_allclose(mag, 1 / np.sqrt(1 + (2 * np.pi * f)**2))


def test_list_of_systems_overlaid_with_legend():
    cplt = bode_plot([lag(), ct.tf([2], [1, 1])], OMEGA)
    assert cplt.lines.shape == (2, 1)
    assert len(cplt.lines[0, 0]) == 2
    np.testing.assert_allclose(xy(cplt, 0, k=0)[1], LAG_MAG, rtol=1e-5)
    np.testing.assert_allclose(xy(cplt, 0, k=1)[1], 2 * LAG_MAG, rtol=1e-5)
    assert any(ax.get_legend() is not None for ax in cplt.axes.flat)


@pytest.mark.parametrize("kwargs", [{"show_legend": False},
                                    {"legend_loc": False}])
def test_legend_suppressed(kwargs):
    cplt = bode_plot([lag(), triple_lag()], OMEGA, **kwargs)
    assert all(ax.get_legend() is None for ax in cplt.axes.flat)


def test_single_response_has_no_legend():
    cplt = bode_plot(lag(), OMEGA)
    assert all(ax.get_legend() is None for ax in cplt.axes.flat)


def test_label_replaces_automatic_labels():
    cplt = bode_plot([lag(), triple_lag()], OMEGA, label=["first", "second"])
    for row in range(2):
        labels = [line.get_label() for line in cplt.lines[row, 0]]
        assert labels == ["first", "second"]


def mimo():
    # H[i, j] = k[i][j]/(s+1)
    num = [[[1], [2]], [[3], [4]]]
    den = [[[1, 1], [1, 1]], [[1, 1], [1, 1]]]
    return ct.tf(num, den)


def test_mimo_separate_subplots():
    cplt = bode_plot(mimo(), OMEGA)
    assert cplt.axes.shape == (4, 2)
    assert cplt.lines.shape == (4, 2)
    ydata = []
    for lines in cplt.lines.flat:
        assert len(lines) == 1
        ydata.append(np.asarray(lines[0].get_ydata()))
    for gain in [1, 2, 3, 4]:
        assert any(np.allclose(y, gain * LAG_MAG, rtol=1e-5) for y in ydata)


def test_mimo_overlay_inputs_and_outputs():
    cplt = bode_plot(mimo(), OMEGA, overlay_inputs=True, overlay_outputs=True)
    assert cplt.lines.shape == (2, 1)
    assert len(cplt.lines[0, 0]) == 4
    assert len(cplt.lines[1, 0]) == 4
    first_values = sorted(line.get_ydata()[0] for line in cplt.lines[0, 0])
    # k * 0.9950372 for k = 1..4
    np.testing.assert_allclose(
        first_values, [0.9950372, 1.9900744, 2.9851116, 3.9801488], rtol=1e-5)


def test_plot_phase_false():
    cplt = bode_plot(lag(), OMEGA, plot_phase=False)
    assert cplt.axes.shape == (1, 1)
    np.testing.assert_allclose(xy(cplt, 0)[1], LAG_MAG, rtol=1e-5)


def test_plot_magnitude_false():
    cplt = bode_plot(lag(), OMEGA, plot_magnitude=False)
    assert cplt.axes.shape == (1, 1)
    np.testing.assert_allclose(xy(cplt, 0)[1], LAG_PHASE, rtol=1e-5)


def test_plot_false_returns_values_without_plotting():
    result = bode_plot(lag(), OMEGA, plot=False)
    assert len(result) == 3
    np.testing.assert_allclose(np.squeeze(result[2]), OMEGA)
    assert plt.get_fignums() == []


def test_plot_true_returns_legacy_values_with_warning():
    with pytest.warns(Warning):
        result = bode_plot(lag(), OMEGA, plot=True)
    assert len(result) == 3
    np.testing.assert_allclose(np.squeeze(result[2]), OMEGA)
    assert plt.get_fignums() != []


def test_supplied_axes_are_used():
    fig, axes = plt.subplots(2, 1, squeeze=False)
    cplt = bode_plot(lag(), OMEGA, ax=axes)
    assert cplt.figure is fig
    assert cplt.axes[0, 0] is axes[0, 0]
    assert cplt.axes[1, 0] is axes[1, 0]


def test_format_string_and_line_keywords():
    cplt = bode_plot(lag(), OMEGA, "--", linewidth=3)
    for row in range(2):
        assert cplt.lines[row, 0][0].get_linestyle() == "--"
        assert cplt.lines[row, 0][0].get_linewidth() == 3


def test_custom_axis_labels():
    cplt = bode_plot(lag(), OMEGA, freq_label="my freq",
                     magnitude_label="my mag", phase_label="my phase")
    assert "my mag" in cplt.axes[0, 0].get_ylabel()
    assert "my phase" in cplt.axes[1, 0].get_ylabel()
    assert "my freq" in cplt.axes[1, 0].get_xlabel()


def test_custom_title():
    cplt = bode_plot(lag(), OMEGA, title="My title")
    texts = [ax.get_title() for ax in cplt.axes.flat]
    if cplt.figure._suptitle is not None:
        texts.append(cplt.figure._suptitle.get_text())
    assert "My title" in texts


# LOOKS WRONG: initial_phase defaults to -180 when wrap_phase is False, I would expect 0 or the natural low-frequency phase, since "closest to -180" would put a differentiator at -270 instead of +90.
# LOOKS WRONG: unwrapped phase is "continuously increasing or decreasing", I would expect only "free of 360 degree jumps", since phase need not be monotonic (e.g. a lead-lag system).
# LOOKS WRONG: omega, omega_limits and omega_num are "ignored if data is not a list of systems", I would expect "ignored if data is frequency response data", since a single LTI system is also accepted.

# NOT SETTLED: legacy return values (plot=True or False): is magnitude absolute or dB, phase in radians or degrees, frequency in rad/s or Hz, and do dB, deg and Hz affect them?
