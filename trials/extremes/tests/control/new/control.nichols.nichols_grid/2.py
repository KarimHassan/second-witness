import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D
from matplotlib.text import Text

from control.nichols import nichols_grid


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def closed_loop(line):
    """Return T = G/(1+G) along a line with x = arg G (deg), y = |G| (dB)."""
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    g = 10 ** (y[keep] / 20) * np.exp(1j * np.deg2rad(x[keep]))
    g = g[np.abs(1 + g) > 0]
    assert g.size > 1
    return g / (1 + g)


def angle_difference(a, b):
    return (np.asarray(a) - b + 180) % 360 - 180


def check_mag_lines(lines, mags_db, rtol=1e-6):
    expected = 10 ** (np.asarray(mags_db, dtype=float) / 20)  # |T| = 10^(dB/20)
    found = set()
    for line in lines:
        got = np.abs(closed_loop(line))
        i = int(np.argmin(np.abs(np.log(expected / np.median(got)))))
        np.testing.assert_allclose(got, expected[i], rtol=rtol)
        found.add(i)
    assert found == set(range(len(expected)))


def check_phase_lines(lines, phases_deg):
    phases = np.asarray(phases_deg, dtype=float)
    found = set()
    for line in lines:
        t = closed_loop(line)
        t = t[np.abs(t) > 0]
        got = np.rad2deg(np.angle(t))
        i = int(np.argmin([np.median(np.abs(angle_difference(got, p)))
                           for p in phases]))
        np.testing.assert_allclose(angle_difference(got, phases[i]), 0,
                                   atol=1e-4)
        found.add(i)
    assert found == set(range(len(phases)))


def label_number(label):
    text = label.get_text().replace("\u2212", "-")
    match = re.search(r"[-+]?\d+(\.\d+)?", text)
    assert match is not None, text
    return float(match.group())


def test_returns_four_lists_of_matching_artists():
    result = nichols_grid()
    assert len(result) == 4
    mag_lines, phase_lines, mag_labels, phase_labels = result
    assert len(mag_lines) > 0
    assert len(phase_lines) > 0
    assert all(isinstance(line, Line2D) for line in mag_lines + phase_lines)
    assert all(isinstance(t, Text) for t in mag_labels + phase_labels)
    assert len(mag_labels) == len(mag_lines)
    assert len(phase_labels) == len(phase_lines)


def test_default_contours_have_constant_closed_loop_values():
    mag_lines, phase_lines, _, _ = nichols_grid()
    for line in mag_lines:
        got = np.abs(closed_loop(line))
        # one iso-gain line: every point has the same |T|
        np.testing.assert_allclose(got, np.median(got), rtol=1e-6)
    for line in phase_lines:
        t = closed_loop(line)
        got = np.rad2deg(np.angle(t[np.abs(t) > 0]))
        # one iso-phase line: every point has the same arg T
        np.testing.assert_allclose(angle_difference(got, got[len(got) // 2]),
                                   0, atol=1e-4)


def test_custom_magnitudes():
    mags = [-12.0, -3.0, 6.0]
    mag_lines = nichols_grid(cl_mags=mags)[0]
    # |T| = 10^(-12/20)=0.2512, 10^(-3/20)=0.7079, 10^(6/20)=1.9953
    check_mag_lines(mag_lines, mags)


def test_custom_phases():
    phases = [-30.0, -90.0, -150.0, -270.0]
    phase_lines = nichols_grid(cl_phases=phases)[1]
    # arg T equals the requested phase, modulo 360
    check_phase_lines(phase_lines, phases)


def test_magnitude_labels_correspond_to_lines():
    mag_lines, _, mag_labels, _ = nichols_grid(cl_mags=[-12, -3, 6])
    assert len(mag_labels) == len(mag_lines)
    for line, label in zip(mag_lines, mag_labels):
        # dB value of the line = 20*log10|T|
        value = 20 * np.log10(np.median(np.abs(closed_loop(line))))
        np.testing.assert_allclose(label_number(label), value, rtol=1e-6)


def test_phase_labels_correspond_to_lines():
    _, phase_lines, _, phase_labels = nichols_grid(cl_phases=[-30, -90, -270])
    assert len(phase_labels) == len(phase_lines)
    for line, label in zip(phase_lines, phase_labels):
        t = closed_loop(line)
        value = np.rad2deg(np.angle(t[len(t) // 2]))  # arg T of this line
        np.testing.assert_allclose(
            angle_difference(label_number(label), value), 0, atol=1e-4)


def test_phase_labels_can_be_turned_off():
    ax = plt.figure().add_subplot()
    _, phase_lines, mag_labels, phase_labels = nichols_grid(
        ax=ax, label_cl_phases=False)
    assert len(phase_lines) > 0
    assert all(t is None or not t.get_text() or not t.get_visible()
               for t in phase_labels)
    visible = [t for t in ax.texts if t.get_text() and t.get_visible()]
    assert all(t in mag_labels for t in visible)


@pytest.mark.parametrize("style, code", [("dotted", ":"), ("dashed", "--"),
                                         ("solid", "-")])
def test_line_style(style, code):
    mag_lines, phase_lines, _, _ = nichols_grid(line_style=style)
    assert all(line.get_linestyle() == code
               for line in mag_lines + phase_lines)


def test_default_line_style_is_dotted():
    mag_lines, phase_lines, _, _ = nichols_grid()
    assert all(line.get_linestyle() == ":"
               for line in mag_lines + phase_lines)


def test_draws_on_given_axes_only():
    fig, (ax1, ax2) = plt.subplots(1, 2)
    plt.sca(ax2)
    mag_lines, phase_lines, _, _ = nichols_grid(ax=ax1)
    assert all(line.axes is ax1 for line in mag_lines + phase_lines)
    assert len(ax2.lines) == 0


def test_draws_on_current_axes_by_default():
    ax = plt.figure().add_subplot()
    mag_lines, phase_lines, _, _ = nichols_grid()
    assert all(line.axes is ax for line in mag_lines + phase_lines)


def test_very_small_magnitude():
    mag_lines = nichols_grid(cl_mags=[-240.0])[0]
    # |T| = 10^(-240/20) = 1e-12
    check_mag_lines(mag_lines, [-240.0])
    for line in mag_lines:
        y = np.asarray(line.get_ydata(), dtype=float)
        # G = T/(1-T) is about T, so |G| in dB = -240 (to about 1e-11 dB)
        np.testing.assert_allclose(y[np.isfinite(y)], -240.0, rtol=1e-6)


def test_very_large_magnitude():
    mag_lines = nichols_grid(cl_mags=[200.0])[0]
    # |T| = 10^(200/20) = 1e10; |1+G| is about 1e-10, so round-off in
    # reconstructing 1+G is about 1e-16/1e-10 = 1e-6 relative
    check_mag_lines(mag_lines, [200.0], rtol=1e-4)


def test_second_call_on_same_axes_uses_new_inputs():
    ax = plt.figure().add_subplot()
    nichols_grid(cl_mags=[-6], cl_phases=[-45], ax=ax)
    mag_lines, phase_lines, _, _ = nichols_grid(
        cl_mags=[-20], cl_phases=[-120], ax=ax)
    # |T| = 10^(-20/20) = 0.1; arg T = -120 deg
    check_mag_lines(mag_lines, [-20])
    check_phase_lines(phase_lines, [-120])


# NOT SETTLED: order of the returned lines relative to the inputs, should cl_mag_lines and cl_phase_lines follow the order of cl_mags and cl_phases, or may they be reordered?
# NOT SETTLED: contents of cl_phase_labels when label_cl_phases is False, should it be an empty list or one placeholder per phase line?
