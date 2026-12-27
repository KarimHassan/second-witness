import matplotlib

matplotlib.use("Agg")

import control as ct
import matplotlib.pyplot as plt
import numpy as np
import pytest

from control.freqplot import bode_plot

OMEGA = np.array([0.1, 1.0, 10.0])
ATAN01 = 5.710593137499643   # atan(0.1) in degrees
ATAN10 = 84.28940686250037   # atan(10) in degrees


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def lag(gain=1.0):
    return ct.tf([gain], [1.0, 1.0])


def plot(data, omega=OMEGA, **kwargs):
    kwargs.setdefault("dB", False)
    kwargs.setdefault("deg", True)
    kwargs.setdefault("Hz", False)
    return bode_plot(data, omega, **kwargs)


def xy(cplt, row, col=0, k=0):
    line = cplt.lines[row, col][k]
    return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


def test_first_order_magnitude_and_phase():
    cplt = plot(lag())
    assert cplt.lines.shape == (2, 1)
    assert cplt.axes.shape == (2, 1)
    assert isinstance(cplt.figure, matplotlib.figure.Figure)
    x, mag = xy(cplt, 0)
    check(x, OMEGA)
    # |1/(1+jw)| = 1/sqrt(1+w^2): 1/sqrt(1.01), 1/sqrt(2), 1/sqrt(101)
    check(mag, [1 / np.sqrt(1.01), 1 / np.sqrt(2), 1 / np.sqrt(101)])
    x, phase = xy(cplt, 1)
    check(x, OMEGA)
    # -atan(w): -atan(0.1), -45, -atan(10)
    check(phase, [-ATAN01, -45.0, -ATAN10])


def test_decibels():
    _, mag = xy(plot(lag(), dB=True), 0)
    # 20*log10(1/sqrt(1+w^2)) = -10*log10(1+w^2)
    check(mag, [-10 * np.log10(1.01), -10 * np.log10(2), -10 * np.log10(101)])


def test_radians():
    _, phase = xy(plot(lag(), deg=False), 1)
    # -atan(w) in radians
    check(phase, [-np.arctan(0.1), -np.pi / 4, -np.arctan(10)])


def test_hz_frequency_axis():
    cplt = plot(lag(), Hz=True)
    for row in (0, 1):
        x, _ = xy(cplt, row)
        # f = w/(2 pi)
        check(x, OMEGA / (2 * np.pi))
    _, mag = xy(cplt, 0)
    # omega is still in rad/s, so the response is unchanged
    check(mag, 1 / np.sqrt(1 + OMEGA**2))


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain(gain):
    cplt = plot(lag(gain))
    _, mag = xy(cplt, 0)
    # gain/sqrt(1+w^2)
    check(mag, gain / np.sqrt(1 + OMEGA**2))
    _, phase = xy(cplt, 1)
    # a positive gain does not change phase
    check(phase, [-ATAN01, -45.0, -ATAN10])


@pytest.mark.parametrize("gain", [1e-12, 1e12])
def test_extreme_gain_decibels(gain):
    _, mag = xy(plot(lag(gain), dB=True), 0)
    # 20*log10(gain) - 10*log10(1+w^2)
    check(mag, 20 * np.log10(gain) - 10 * np.log10(1 + OMEGA**2))


@pytest.mark.parametrize("a", [1e-12, 1e12])
def test_extreme_frequency_scale(a):
    cplt = plot(ct.tf([a], [1.0, a]), a * OMEGA)
    x, mag = xy(cplt, 0)
    check(x, a * OMEGA)
    # |a/(j a u + a)| = 1/sqrt(1+u^2), u = 0.1, 1, 10
    check(mag, 1 / np.sqrt(1 + OMEGA**2))
    _, phase = xy(cplt, 1)
    # -atan(u)
    check(phase, [-ATAN01, -45.0, -ATAN10])


@pytest.mark.parametrize("w", [1e-12, 1e12])
def test_integrator_extreme_magnitude(w):
    omega = w * np.array([1.0, 2.0, 4.0])
    cplt = plot(ct.tf([1.0], [1.0, 0.0]), omega)
    _, mag = xy(cplt, 0)
    # |1/(jw)| = 1/w
    check(mag, [1 / w, 1 / (2 * w), 1 / (4 * w)])
    _, phase = xy(cplt, 1)
    # integrator phase is -90
    check(phase, [-90.0, -90.0, -90.0])


def test_frequency_response_data():
    resp = [1 - 1j, -2j, -3 - 3j]
    cplt = plot(ct.frd(resp, OMEGA), omega=None)
    x, mag = xy(cplt, 0)
    check(x, OMEGA)
    # sqrt(1+1), 2, sqrt(9+9)
    check(mag, [np.sqrt(2), 2.0, 3 * np.sqrt(2)])
    _, phase = xy(cplt, 1)
    # angles of the three points
    check(phase, [-45.0, -90.0, -135.0])


def test_discrete_time():
    dt = 0.1
    omega = np.array([1.0, 5.0, 10.0])
    cplt = plot(ct.tf([1.0], [1.0, -0.5], dt), omega)
    # G(z) = 1/(z-0.5) with z = exp(j w dt)
    expected = 1 / (np.exp(1j * omega * dt) - 0.5)
    _, mag = xy(cplt, 0)
    check(mag, np.abs(expected))
    _, phase = xy(cplt, 1)
    check(phase, np.degrees(np.angle(expected)))


def test_unwrapped_phase_default():
    cplt = plot(ct.tf([1.0], [1.0, 3.0, 3.0, 1.0]), wrap_phase=False)
    _, mag = xy(cplt, 0)
    # (1+w^2)^(-3/2)
    check(mag, (1 + OMEGA**2) ** -1.5)
    _, phase = xy(cplt, 1)
    # -3*atan(w)
    check(phase, [-3 * ATAN01, -135.0, -3 * ATAN10])


def test_wrapped_phase():
    cplt = plot(ct.tf([1.0], [1.0, 3.0, 3.0, 1.0]), wrap_phase=True)
    _, phase = xy(cplt, 1)
    # last point: -3*atan(10) is below -180, so add 360
    check(phase, [-3 * ATAN01, -135.0, 360 - 3 * ATAN10])


def test_wrap_phase_threshold():
    cplt = plot(ct.tf([1.0], [1.0, 3.0, 3.0, 1.0]), wrap_phase=-90.0)
    _, phase = xy(cplt, 1)
    # values below -90 are offset by 360: -135+360 = 225
    check(phase, [-3 * ATAN01, 225.0, 360 - 3 * ATAN10])


def test_default_initial_phase_of_differentiator():
    cplt = plot(ct.tf([1.0, 0.0], [1.0]))
    _, phase = xy(cplt, 1)
    # angle of jw is 90; the equivalent closest to -180 is 90-360 = -270
    check(phase, [-270.0, -270.0, -270.0])


def test_initial_phase_second_call():
    system = lag()
    _, first = xy(plot(system), 1)
    check(first, [-ATAN01, -45.0, -ATAN10])
    _, second = xy(plot(system, initial_phase=360.0), 1)
    # shift by 360 so the first point is closest to 360
    check(second, [360 - ATAN01, 315.0, 360 - ATAN10])


def test_setting_change_on_second_call():
    system = lag(10.0)
    _, first = xy(plot(system, dB=False), 0)
    check(first, 10 / np.sqrt(1 + OMEGA**2))
    _, second = xy(plot(system, dB=True), 0)
    # 20*log10(10) - 10*log10(1+w^2)
    check(second, 20 - 10 * np.log10(1 + OMEGA**2))


def test_omega_change_on_second_call():
    system = lag()
    plot(system)
    omega = np.array([2.0, 3.0, 4.0])
    x, mag = xy(plot(system, omega), 0)
    check(x, omega)
    # 1/sqrt(5), 1/sqrt(10), 1/sqrt(17)
    check(mag, [1 / np.sqrt(5), 1 / np.sqrt(10), 1 / np.sqrt(17)])


def test_omega_limits_and_number():
    cplt = plot(lag(), None, omega_limits=[0.1, 100.0], omega_num=25)
    x, mag = xy(cplt, 0)
    assert len(x) == 25
    # requested end points
    check([x[0], x[-1]], [0.1, 100.0])
    check(mag, 1 / np.sqrt(1 + x**2))


def test_omega_limits_in_hz():
    cplt = plot(lag(), None, omega_limits=[1.0, 10.0], omega_num=20, Hz=True)
    x, mag = xy(cplt, 0)
    assert len(x) == 20
    # limits are given in Hz
    check([x[0], x[-1]], [1.0, 10.0])
    # w = 2 pi f
    check(mag, 1 / np.sqrt(1 + (2 * np.pi * x) ** 2))


def test_list_of_systems_and_labels():
    cplt = plot([lag(), lag(2.0)], label=["one", "two"])
    assert len(cplt.lines[0, 0]) == 2
    assert [line.get_label() for line in cplt.lines[0, 0]] == ["one", "two"]
    _, mag = xy(cplt, 0, k=1)
    # 2/sqrt(1+w^2)
    check(mag, 2 / np.sqrt(1 + OMEGA**2))


def test_two_inputs():
    system = ct.tf([[[1.0], [2.0]]], [[[1.0, 1.0], [1.0, 2.0]]])
    cplt = plot(system)
    assert cplt.lines.shape == (2, 2)
    _, mag = xy(cplt, 0, 1)
    # |2/(jw+2)| = 2/sqrt(4+w^2)
    check(mag, 2 / np.sqrt(4 + OMEGA**2))
    _, phase = xy(cplt, 1, 1)
    # -atan(w/2)
    check(phase, -np.degrees(np.arctan(OMEGA / 2)))


def test_magnitude_only():
    cplt = plot(lag(), plot_phase=False)
    assert cplt.lines.shape == (1, 1)
    _, mag = xy(cplt, 0)
    check(mag, 1 / np.sqrt(1 + OMEGA**2))


def test_phase_only():
    cplt = plot(lag(), plot_magnitude=False)
    assert cplt.lines.shape == (1, 1)
    _, phase = xy(cplt, 0)
    check(phase, [-ATAN01, -45.0, -ATAN10])


def test_supplied_axes_are_used():
    _, axes = plt.subplots(2, 1, squeeze=False)
    cplt = plot(lag(), ax=axes)
    assert cplt.axes[0, 0] is axes[0, 0]
    assert cplt.axes[1, 0] is axes[1, 0]


def test_plot_false_returns_values_without_plot():
    mag, _, omega = bode_plot(lag(), OMEGA, plot=False, dB=False)
    check(np.ravel(omega), OMEGA)
    # 1/sqrt(1+w^2)
    check(np.ravel(mag), 1 / np.sqrt(1 + OMEGA**2))
    assert plt.get_fignums() == []


# LOOKS WRONG: wrap_phase=False makes phase "continuously increasing or decreasing", I would expect only "continuous, without 360-degree jumps", since phase of many systems is not monotonic.
# LOOKS WRONG: default initial_phase of -180 with "closest value" puts a differentiator at -270 and small positive phase leads near -360, I would expect +90 and small positive values, the usual Bode convention.

# NOT SETTLED: legacy return units with plot=True or False, should mag and phase follow dB and deg, or always be absolute magnitude and radians?
