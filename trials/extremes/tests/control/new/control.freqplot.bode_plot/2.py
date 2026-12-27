import matplotlib

matplotlib.use("Agg")

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import control
from control.freqplot import bode_plot


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def xy(cplt, row, col=0, index=0):
    line = cplt.lines[row, col][index]
    return (np.asarray(line.get_xdata(), dtype=float),
            np.asarray(line.get_ydata(), dtype=float))


def lag():
    return control.tf([1], [1, 1])


def test_siso_shapes_and_figure():
    cplt = bode_plot(lag(), omega=np.array([0.1, 1.0, 10.0]))
    assert cplt.lines.shape == (2, 1)
    assert cplt.axes.shape == (2, 1)
    assert len(cplt.lines[0, 0]) == 1
    assert len(cplt.lines[1, 0]) == 1
    assert isinstance(cplt.figure, plt.Figure)


def test_first_order_magnitude_and_phase():
    w = np.array([0.1, 1.0, 10.0])
    cplt = bode_plot(lag(), omega=w)
    x_mag, mag = xy(cplt, 0)
    x_ph, phase = xy(cplt, 1)
    np.testing.assert_allclose(x_mag, w, rtol=1e-9)
    np.testing.assert_allclose(x_ph, w, rtol=1e-9)
    # |1/(1+jw)| = 1/sqrt(1+w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    np.testing.assert_allclose(
        mag, [1/np.sqrt(1.01), 1/np.sqrt(2), 1/np.sqrt(101)], rtol=1e-6)
    # phase = -atan(w) in degrees; atan(1) = 45
    np.testing.assert_allclose(
        phase, [-np.degrees(np.arctan(0.1)), -45.0,
                -np.degrees(np.arctan(10.0))], rtol=1e-6)


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain_linear_magnitude(gain):
    cplt = bode_plot(control.tf([gain], [1, 1]), omega=np.array([1.0, 10.0]))
    _, mag = xy(cplt, 0)
    _, phase = xy(cplt, 1)
    # gain/sqrt(1+1), gain/sqrt(1+100)
    np.testing.assert_allclose(
        mag, [gain/np.sqrt(2), gain/np.sqrt(101)], rtol=1e-6)
    # a positive gain does not change the phase
    np.testing.assert_allclose(
        phase, [-45.0, -np.degrees(np.arctan(10.0))], rtol=1e-6)


@pytest.mark.parametrize("gain, offset_db", [(1e-12, -240.0), (1e12, 240.0)])
def test_extreme_gain_in_db(gain, offset_db):
    cplt = bode_plot(
        control.tf([gain], [1, 1]), omega=np.array([1.0, 10.0]), dB=True)
    _, mag = xy(cplt, 0)
    # 20*log10(gain) = -240 or +240; minus 10*log10(2) and 10*log10(101)
    np.testing.assert_allclose(
        mag, [offset_db - 10*np.log10(2), offset_db - 10*np.log10(101)],
        rtol=1e-6)


@pytest.mark.parametrize("w0", [1e-12, 1e12])
def test_extreme_frequency_scale(w0):
    w = np.array([w0, 10*w0])
    cplt = bode_plot(control.tf([w0], [1, w0]), omega=w)
    x, mag = xy(cplt, 0)
    _, phase = xy(cplt, 1)
    np.testing.assert_allclose(x, w, rtol=1e-9)
    # w0/|j*w + w0| at w/w0 = 1, 10: 1/sqrt(2), 1/sqrt(101)
    np.testing.assert_allclose(
        mag, [1/np.sqrt(2), 1/np.sqrt(101)], rtol=1e-6)
    # -atan(1) = -45, -atan(10)
    np.testing.assert_allclose(
        phase, [-45.0, -np.degrees(np.arctan(10.0))], rtol=1e-6)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_frequency_response_data_input(scale):
    w = np.array([1.0, 2.0, 4.0])
    resp = scale * np.array([1 - 1j, -2j, -3 - 3j])
    cplt = bode_plot(control.frd(resp, w))
    x, mag = xy(cplt, 0)
    _, phase = xy(cplt, 1)
    np.testing.assert_allclose(x, w, rtol=1e-9)
    # |1-j| = sqrt(2), |-2j| = 2, |-3-3j| = 3*sqrt(2), all times scale
    np.testing.assert_allclose(
        mag, scale*np.array([np.sqrt(2), 2, 3*np.sqrt(2)]), rtol=1e-6)
    # angles -45, -90, -135 (continuous)
    np.testing.assert_allclose(phase, [-45, -90, -135], rtol=1e-6)


def test_phase_in_radians():
    cplt = bode_plot(lag(), omega=np.array([1.0, 10.0]), deg=False)
    _, phase = xy(cplt, 1)
    # -atan(1) = -pi/4, -atan(10)
    np.testing.assert_allclose(
        phase, [-np.pi/4, -np.arctan(10.0)], rtol=1e-6)


def test_hz_converts_frequency_axis_only():
    w = 2*np.pi*np.array([1.0, 10.0])
    cplt = bode_plot(lag(), omega=w, Hz=True)
    x, mag = xy(cplt, 0)
    # f = w/(2*pi) = 1, 10
    np.testing.assert_allclose(x, [1.0, 10.0], rtol=1e-9)
    # magnitude is evaluated at w rad/s: 1/sqrt(1+w^2)
    np.testing.assert_allclose(mag, 1/np.sqrt(1 + w**2), rtol=1e-6)


def test_phase_is_unwrapped_by_default():
    w = np.logspace(-1, 2, 61)
    cplt = bode_plot(control.tf([1], [1, 3, 3, 1]), omega=w)
    _, phase = xy(cplt, 1)
    # 1/(s+1)^3 has phase -3*atan(w), running continuously toward -270
    np.testing.assert_allclose(phase, -3*np.degrees(np.arctan(w)), rtol=1e-6)


def test_wrap_phase_true():
    w = np.array([0.1, 1.0, 10.0])
    cplt = bode_plot(
        control.tf([1], [1, 3, 3, 1]), omega=w, wrap_phase=True)
    _, phase = xy(cplt, 1)
    # -3*atan(w) = -17.13, -135, -252.87; wrapped to [-180, 180):
    # the last becomes -252.87 + 360 = 107.13
    raw = -3*np.degrees(np.arctan(w))
    np.testing.assert_allclose(
        phase, [raw[0], -135.0, raw[2] + 360], rtol=1e-6)


def test_wrap_phase_float():
    w = np.array([0.1, 1.0, 10.0])
    cplt = bode_plot(
        control.tf([1], [1, 3, 3, 1]), omega=w, wrap_phase=-90.0)
    _, phase = xy(cplt, 1)
    # values below -90 are offset by 360: -135+360 = 225, -252.87+360 = 107.13
    raw = -3*np.degrees(np.arctan(w))
    np.testing.assert_allclose(
        phase, [raw[0], 225.0, raw[2] + 360], rtol=1e-6)


def test_default_initial_phase_near_minus_180():
    w = np.array([0.1, 1.0])
    cplt = bode_plot(control.tf([-1], [1, 1]), omega=w)
    _, phase = xy(cplt, 1)
    # 180 - atan(w) is shifted by -360 to be closest to -180:
    # -180 - atan(0.1), -180 - 45
    np.testing.assert_allclose(
        phase, [-180 - np.degrees(np.arctan(0.1)), -225.0], rtol=1e-6)


def test_initial_phase_setting():
    w = np.array([0.1, 1.0])
    cplt = bode_plot(lag(), omega=w, initial_phase=360)
    _, phase = xy(cplt, 1)
    # closest to 360: 360 - atan(0.1), 360 - 45
    np.testing.assert_allclose(
        phase, [360 - np.degrees(np.arctan(0.1)), 315.0], rtol=1e-6)


def test_discrete_time_uses_unit_circle():
    dt = 0.1
    w = np.array([1.0, 5.0, 20.0])
    cplt = bode_plot(control.tf([1], [1, -0.5], dt), omega=w)
    _, mag = xy(cplt, 0)
    # H = 1/(exp(j*w*dt) - 0.5)
    np.testing.assert_allclose(
        mag, np.abs(1/(np.exp(1j*w*dt) - 0.5)), rtol=1e-6)


@pytest.mark.parametrize("limits", [(1e-12, 1e-10), (0.1, 10.0), (1e10, 1e12)])
def test_omega_limits_and_number(limits):
    cplt = bode_plot(lag(), omega_limits=limits, omega_num=17)
    x, mag = xy(cplt, 0)
    assert x.size == 17
    np.testing.assert_allclose([x[0], x[-1]], limits, rtol=1e-6)
    # 1/sqrt(1+w^2) at the plotted frequencies
    np.testing.assert_allclose(mag, 1/np.sqrt(1 + x**2), rtol=1e-6)


def test_two_element_omega_list_is_limits():
    cplt = bode_plot(lag(), omega=[0.1, 10.0], omega_num=11)
    x, _ = xy(cplt, 0)
    assert x.size == 11
    np.testing.assert_allclose([x[0], x[-1]], [0.1, 10.0], rtol=1e-6)


def test_omega_limits_in_hz():
    cplt = bode_plot(lag(), omega_limits=[1.0, 100.0], omega_num=9, Hz=True)
    x, mag = xy(cplt, 0)
    np.testing.assert_allclose([x[0], x[-1]], [1.0, 100.0], rtol=1e-6)
    # w = 2*pi*f
    np.testing.assert_allclose(
        mag, 1/np.sqrt(1 + (2*np.pi*x)**2), rtol=1e-6)


def test_list_of_systems_and_labels():
    w = np.array([1.0, 10.0])
    cplt = bode_plot(
        [lag(), control.tf([5], [1, 1])], omega=w, label=["one", "five"])
    assert len(cplt.lines[0, 0]) == 2
    assert [line.get_label() for line in cplt.lines[0, 0]] == ["one", "five"]
    _, first = xy(cplt, 0, index=0)
    _, second = xy(cplt, 0, index=1)
    # 1/sqrt(1+w^2) and 5 times that
    np.testing.assert_allclose(first, 1/np.sqrt(1 + w**2), rtol=1e-6)
    np.testing.assert_allclose(second, 5/np.sqrt(1 + w**2), rtol=1e-6)


def test_mimo_shape():
    sys = control.ss(-np.eye(2), np.eye(2), np.array([[1, 2], [3, 4]]),
                     np.zeros((2, 2)))
    cplt = bode_plot(sys, omega=np.array([0.1, 1.0, 10.0]))
    # 2 outputs x (magnitude, phase) rows = 4; 2 input columns
    assert cplt.lines.shape == (4, 2)
    assert cplt.axes.shape == (4, 2)


def test_magnitude_only():
    w = np.array([1.0, 10.0])
    cplt = bode_plot(lag(), omega=w, plot_phase=False)
    assert cplt.lines.shape == (1, 1)
    _, mag = xy(cplt, 0)
    np.testing.assert_allclose(mag, 1/np.sqrt(1 + w**2), rtol=1e-6)


def test_phase_only():
    cplt = bode_plot(lag(), omega=np.array([1.0, 10.0]), plot_magnitude=False)
    assert cplt.lines.shape == (1, 1)
    _, phase = xy(cplt, 0)
    np.testing.assert_allclose(
        phase, [-45.0, -np.degrees(np.arctan(10.0))], rtol=1e-6)


def test_plot_false_returns_values_without_plotting():
    w = np.array([0.1, 1.0, 10.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mag, _, omega = bode_plot(lag(), omega=w, plot=False)
    assert plt.get_fignums() == []
    np.testing.assert_allclose(np.squeeze(omega), w, rtol=1e-9)
    # 1/sqrt(1+w^2)
    np.testing.assert_allclose(
        np.squeeze(mag), 1/np.sqrt(1 + w**2), rtol=1e-6)


def test_second_call_same_system_new_settings():
    sys = lag()
    bode_plot(sys, omega=np.array([1.0, 10.0]))
    plt.close("all")
    w = np.array([2.0, 20.0])
    cplt = bode_plot(sys, omega=w, dB=True, deg=False)
    x, mag = xy(cplt, 0)
    _, phase = xy(cplt, 1)
    np.testing.assert_allclose(x, w, rtol=1e-9)
    # -10*log10(1+4), -10*log10(1+400)
    np.testing.assert_allclose(
        mag, [-10*np.log10(5), -10*np.log10(401)], rtol=1e-6)
    np.testing.assert_allclose(phase, -np.arctan(w), rtol=1e-6)


def test_second_call_new_system_same_omega():
    w = np.array([1.0, 10.0])
    bode_plot(lag(), omega=w)
    plt.close("all")
    cplt = bode_plot(control.tf([1], [1, 2]), omega=w)
    _, mag = xy(cplt, 0)
    # 1/sqrt(4+1), 1/sqrt(4+100)
    np.testing.assert_allclose(
        mag, [1/np.sqrt(5), 1/np.sqrt(104)], rtol=1e-6)


# LOOKS WRONG: `initial_phase` defaults to -180 when wrap_phase is False; a reference of 0 would be expected, since a system with a small positive low-frequency phase (e.g. s+1) would be drawn near -360 degrees.
# NOT SETTLED: legacy return values (`plot` given): is the phase in radians or degrees, and do `dB` and `deg` change the returned magnitude and phase?
