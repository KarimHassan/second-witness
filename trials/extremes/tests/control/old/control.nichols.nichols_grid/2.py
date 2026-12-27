import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D
from matplotlib.text import Text

from control.nichols import nichols_grid

MAGS = [-12.0, -3.0, 3.0, 6.0]  # dB
PHASES = [-30.0, -90.0, -150.0, -210.0, -300.0]  # degrees


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def open_loop(line):
    """Open-loop L at each usable vertex (x = phase in deg, y = gain in dB)."""
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    L = 10.0 ** (y[ok] / 20.0) * np.exp(1j * np.radians(x[ok]))
    # Drop points at the singularity L = -1 and at the origin
    L = L[(np.abs(1 + L) > 1e-6) & (np.abs(L) > 1e-12)]
    assert L.size > 1
    return L


def closed_loop(line):
    """Unity negative feedback: T = L / (1 + L)."""
    L = open_loop(line)
    return L / (1 + L)


def wrap(deg):
    """Wrap an angle difference into [-180, 180)."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def line_gain(line):
    gain = 20 * np.log10(np.abs(closed_loop(line)))
    np.testing.assert_allclose(gain, np.median(gain), atol=1e-3)
    return np.median(gain)


def line_phase(line):
    phase = np.degrees(np.angle(closed_loop(line)))
    ref = phase[len(phase) // 2]
    np.testing.assert_allclose(wrap(phase - ref), 0.0, atol=1e-3)
    return ref


def label_number(label):
    text = label.get_text().replace("\u2212", "-")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    assert match, f"no number in label {text!r}"
    return float(match.group())


def test_returns_four_lists_of_artists():
    result = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)
    assert len(result) == 4  # mag lines, phase lines, mag labels, phase labels
    mag_lines, phase_lines, mag_labels, phase_labels = result
    for item in result:
        assert isinstance(item, list)
        assert len(item) > 0
    assert all(isinstance(a, Line2D) for a in mag_lines + phase_lines)
    assert all(isinstance(a, Text) for a in mag_labels + phase_labels)


def test_labels_match_lines_in_number():
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES)
    assert len(mag_labels) == len(mag_lines)  # one entry per gain contour
    assert len(phase_labels) == len(phase_lines)  # one entry per phase contour


def test_custom_magnitude_contours_have_requested_gain():
    mag_lines = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)[0]
    found = [line_gain(line) for line in mag_lines]
    # Every contour is one of the requested dB values, and none is missing
    for gain in found:
        assert np.min(np.abs(np.array(MAGS) - gain)) < 1e-3
    for mag in MAGS:
        assert np.min(np.abs(np.array(found) - mag)) < 1e-3


def test_custom_phase_contours_have_requested_phase():
    phase_lines = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)[1]
    found = [line_phase(line) for line in phase_lines]
    for phase in found:
        assert np.min(np.abs(wrap(np.array(PHASES) - phase))) < 1e-3
    for phase in PHASES:
        assert np.min(np.abs(wrap(np.array(found) - phase))) < 1e-3


def test_zero_db_contour_is_vertical_line_in_nyquist_plane():
    mag_lines = nichols_grid(cl_mags=[0.0], cl_phases=[-90.0])[0]
    for line in mag_lines:
        # 0 dB: |L| = |1 + L|  =>  Re(L) = -1/2
        L = open_loop(line)
        np.testing.assert_allclose(L.real / np.maximum(1, np.abs(L)),
                                   -0.5 / np.maximum(1, np.abs(L)),
                                   atol=1e-6)


def test_six_db_contour_lies_on_m_circle():
    mag_lines = nichols_grid(cl_mags=[6.0], cl_phases=[-90.0])[0]
    # M = 10**(6/20) = 1.995262, M**2 = 3.981072
    center = -1.335450  # -M**2/(M**2 - 1) = -3.981072/2.981072
    radius = 0.669311   # M/(M**2 - 1) = 1.995262/2.981072
    for line in mag_lines:
        np.testing.assert_allclose(np.abs(open_loop(line) - center), radius,
                                   atol=1e-5)


def test_minus_90_degree_contour_lies_on_n_circle():
    phase_lines = nichols_grid(cl_mags=[6.0], cl_phases=[-90.0])[1]
    for line in phase_lines:
        # T = -jm  =>  L = (-m**2 - jm)/(1 + m**2)
        # =>  |L + 1/2| = 1/2, with Im(L) < 0
        L = open_loop(line)
        np.testing.assert_allclose(np.abs(L + 0.5), 0.5, atol=1e-6)
        assert np.all(L.imag <= 1e-9)


def test_magnitude_labels_correspond_to_their_lines():
    mag_lines, _, mag_labels, _ = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)
    for line, label in zip(mag_lines, mag_labels):
        # label shows the dB value of the contour at the same index
        assert label_number(label) == pytest.approx(line_gain(line), abs=0.05)


def test_phase_labels_correspond_to_their_lines():
    _, phase_lines, _, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES)
    for line, label in zip(phase_lines, phase_labels):
        # same angle modulo 360 degrees
        assert abs(wrap(label_number(label) - line_phase(line))) < 0.05


def test_default_grid_contains_valid_contours():
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid()
    assert mag_lines and phase_lines
    assert len(mag_labels) == len(mag_lines)
    assert len(phase_labels) == len(phase_lines)
    for line in mag_lines:
        line_gain(line)  # asserts constant closed-loop gain
    for line in phase_lines:
        line_phase(line)  # asserts constant closed-loop phase


def test_uses_current_axes_when_ax_is_none():
    _, ax = plt.subplots()
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES)
    assert all(line in ax.lines for line in mag_lines + phase_lines)
    assert all(label in ax.texts for label in mag_labels + phase_labels)


def test_draws_on_given_axes_only():
    _, (target, other) = plt.subplots(1, 2)
    plt.sca(other)
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES, ax=target)
    assert all(line in target.lines for line in mag_lines + phase_lines)
    assert all(label in target.texts for label in mag_labels + phase_labels)
    assert len(other.lines) == 0
    assert len(other.texts) == 0


@pytest.mark.parametrize("style, expected", [
    ("dotted", ":"),
    ("dashed", "--"),
    ("solid", "-"),
])
def test_line_style_is_applied(style, expected):
    mag_lines, phase_lines, _, _ = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES, line_style=style)
    assert all(l.get_linestyle() == expected for l in mag_lines + phase_lines)


def test_default_line_style_is_dotted():
    mag_lines, phase_lines, _, _ = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)
    assert all(l.get_linestyle() == ":" for l in mag_lines + phase_lines)


def test_phase_labels_can_be_disabled():
    _, ax = plt.subplots()
    _, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES, ax=ax, label_cl_phases=False)
    assert len(phase_lines) > 0
    assert all(t is None or not t.get_visible() or not t.get_text()
               for t in phase_labels)
    visible = [t for t in ax.texts if t.get_visible() and t.get_text()]
    assert all(t in mag_labels for t in visible)


def test_grid_over_existing_multi_turn_plot_keeps_contour_values():
    _, ax = plt.subplots()
    ax.plot([-700.0, -20.0], [-30.0, 20.0])
    mag_lines, phase_lines, _, _ = nichols_grid(
        cl_mags=[3.0], cl_phases=[-90.0], ax=ax)
    for line in mag_lines:
        assert line_gain(line) == pytest.approx(3.0, abs=1e-3)
    for line in phase_lines:
        assert abs(wrap(line_phase(line) - (-90.0))) < 1e-3


# NOT SETTLED: phase labels when label_cl_phases=False, should cl_phase_labels be an empty list or one placeholder per line?
# NOT SETTLED: axes spanning several 360-degree turns, should the returned lists hold one line per requested value or one per value per turn?
