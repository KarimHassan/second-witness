import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D
from matplotlib.text import Text

from control.nichols import nichols_grid

MAGS = [-12.0, -3.0, 3.0, 6.0]
PHASES = [-315.0, -225.0, -135.0, -45.0]


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def closed_loop(line):
    """Closed-loop response T = L/(1+L) at each usable point of a grid line.

    On a Nichols chart x is the open-loop phase (deg) and y is the open-loop
    gain (dB), so L = 10**(y/20) * exp(j*x*pi/180), with unity feedback.
    """
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    # Drop separators and points so extreme that rounding dominates
    keep = np.isfinite(x) & np.isfinite(y) & (np.abs(y) < 120)
    L = 10 ** (y[keep] / 20) * np.exp(1j * np.deg2rad(x[keep]))
    L = L[np.abs(1 + L) > 1e-6]
    assert L.size > 0
    return L / (1 + L)


def wrap(deg):
    """Wrap an angle difference into [-180, 180)."""
    return (np.asarray(deg) + 180) % 360 - 180


def first_number(text):
    match = re.search(r"-?\d+(\.\d+)?", text.replace("\u2212", "-"))
    assert match, f"no number in label {text!r}"
    return float(match.group())


def test_returns_four_lists_of_the_documented_types():
    result = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)
    assert len(result) == 4  # mag lines, phase lines, mag labels, phase labels
    mag_lines, phase_lines, mag_labels, phase_labels = result
    for items, kind in [(mag_lines, Line2D), (phase_lines, Line2D),
                        (mag_labels, Text), (phase_labels, Text)]:
        assert isinstance(items, list)
        assert len(items) > 0
        assert all(isinstance(item, kind) for item in items)


def test_labels_match_lines_in_number():
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES)
    assert len(mag_labels) == len(mag_lines)  # one label per gain contour
    assert len(phase_labels) == len(phase_lines)  # one per phase contour


def test_magnitude_lines_have_requested_closed_loop_gain():
    mag_lines = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)[0]
    found = set()
    for line in mag_lines:
        gain_db = 20 * np.log10(np.abs(closed_loop(line)))
        # the requested value closest to this contour
        target = min(MAGS, key=lambda m: abs(m - np.median(gain_db)))
        np.testing.assert_allclose(gain_db, target, atol=1e-3)
        found.add(target)
    assert found == set(MAGS)  # every requested gain is drawn


def test_phase_lines_have_requested_closed_loop_phase():
    phase_lines = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)[1]
    found = set()
    for line in phase_lines:
        angle = np.rad2deg(np.angle(closed_loop(line)))
        # e.g. -315 deg is the same direction as -315 + 360 = 45 deg
        target = min(PHASES,
                     key=lambda p: np.max(np.abs(wrap(angle - p))))
        np.testing.assert_allclose(wrap(angle - target), 0, atol=1e-2)
        found.add(target)
    assert found == set(PHASES)  # every requested phase is drawn


def test_magnitude_labels_correspond_to_their_lines():
    mag_lines, _, mag_labels, _ = nichols_grid(cl_mags=MAGS, cl_phases=PHASES)
    for line, label in zip(mag_lines, mag_labels):
        gain_db = np.median(20 * np.log10(np.abs(closed_loop(line))))
        # label shows the contour's own gain, e.g. -12 for the -12 dB line
        assert first_number(label.get_text()) == pytest.approx(gain_db,
                                                              abs=1e-2)


def test_phase_labels_correspond_to_their_lines():
    _, phase_lines, _, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES)
    for line, label in zip(phase_lines, phase_labels):
        T = closed_loop(line)
        angle = np.rad2deg(np.angle(np.mean(T / np.abs(T))))
        # compared modulo 360, so -315 and 45 describe the same contour
        assert wrap(first_number(label.get_text()) - angle) == pytest.approx(
            0, abs=1e-2)


def test_default_grid_contours_are_constant():
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid()
    assert len(mag_lines) > 0 and len(phase_lines) > 0
    assert len(mag_labels) == len(mag_lines)
    assert len(phase_labels) == len(phase_lines)
    for line in mag_lines:
        gain_db = 20 * np.log10(np.abs(closed_loop(line)))
        # iso-gain: every point equals the contour's median gain
        np.testing.assert_allclose(gain_db, np.median(gain_db), atol=1e-3)
    for line in phase_lines:
        T = closed_loop(line)
        unit = T / np.abs(T)
        # iso-phase: every unit phasor equals the first one
        np.testing.assert_allclose(unit, unit[0], atol=1e-4)


def test_grid_is_added_to_the_given_axes_only():
    _, ax = plt.subplots()
    _, other = plt.subplots()  # this is now the current axes
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES, ax=ax)
    for line in mag_lines + phase_lines:
        assert line.axes is ax
    for label in mag_labels + phase_labels:
        assert label.axes is ax
    assert len(other.lines) == 0


def test_grid_uses_current_axes_and_keeps_existing_data():
    _, ax = plt.subplots()
    data, = ax.plot([-270, -90], [-10, 10])
    mag_lines, phase_lines, _, _ = nichols_grid(cl_mags=MAGS,
                                                cl_phases=PHASES)
    assert data in ax.lines
    assert all(line.axes is ax for line in mag_lines + phase_lines)


@pytest.mark.parametrize("style, expected", [
    (None, ":"),       # default is 'dotted', which Matplotlib reports as ':'
    ("dashed", "--"),  # 'dashed' is reported as '--'
    ("solid", "-"),    # 'solid' is reported as '-'
])
def test_line_style_is_applied(style, expected):
    kwargs = {} if style is None else {"line_style": style}
    mag_lines, phase_lines, _, _ = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES, **kwargs)
    assert all(line.get_linestyle() == expected
               for line in mag_lines + phase_lines)


def test_phase_labels_can_be_switched_off():
    _, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=MAGS, cl_phases=PHASES, label_cl_phases=False)
    assert len(phase_lines) > 0  # contours are still drawn
    assert len(mag_labels) > 0   # the flag concerns phase labels only
    # no phase label is shown
    assert all(not (t.get_visible() and t.get_text()) for t in phase_labels)
