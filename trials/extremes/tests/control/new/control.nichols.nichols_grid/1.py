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
    """Return T = G/(1+G) for each finite point (deg, dB) of a grid line."""
    x = np.asarray(line.get_xdata(), dtype=float)
    y = np.asarray(line.get_ydata(), dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    G = 10 ** (y[keep] / 20) * np.exp(1j * np.deg2rad(x[keep]))
    T = G / (1 + G)
    T = T[np.isfinite(T) & (np.abs(T) > 0)]
    assert T.size >= 2
    return T


def check_mag_lines(lines, mags):
    """Every line has constant |T| equal to a requested value; all appear."""
    mags = np.asarray(mags, dtype=float)
    found = set()
    for line in lines:
        got = 20 * np.log10(np.abs(closed_loop(line)))
        i = int(np.argmin(np.abs(mags - np.median(got))))
        np.testing.assert_allclose(got, np.full(got.shape, mags[i]), rtol=1e-6)
        found.add(i)
    assert found == set(range(len(mags)))


def phase_error(T, phase):
    """Angle of T minus phase, in degrees, wrapped to (-180, 180]."""
    return np.rad2deg(np.angle(T * np.exp(-1j * np.deg2rad(phase))))


def check_phase_lines(lines, phases):
    """Every line has constant arg T equal to a requested value; all appear."""
    found = set()
    for line in lines:
        T = closed_loop(line)
        errors = [np.median(np.abs(phase_error(T, p))) for p in phases]
        i = int(np.argmin(errors))
        np.testing.assert_allclose(
            phase_error(T, phases[i]), 0, rtol=0, atol=1e-4)
        found.add(i)
    assert found == set(range(len(phases)))


def label_number(label):
    text = label.get_text().replace("\N{MINUS SIGN}", "-")
    match = re.search(r"-?\d+(\.\d+)?", text)
    assert match is not None
    return float(match.group())


def test_return_types_and_label_correspondence():
    result = nichols_grid(cl_mags=[-12, -3, 6], cl_phases=[-270, -90, -30])
    assert len(result) == 4
    mag_lines, phase_lines, mag_labels, phase_labels = result
    for group, kind in [(mag_lines, Line2D), (phase_lines, Line2D),
                        (mag_labels, Text), (phase_labels, Text)]:
        assert isinstance(group, list)
        assert len(group) > 0
        assert all(isinstance(item, kind) for item in group)
    assert len(mag_labels) == len(mag_lines)
    assert len(phase_labels) == len(phase_lines)


def test_magnitude_contours_have_requested_closed_loop_gain():
    # On each line 20*log10|G/(1+G)| must equal -12, -3 or 6 dB
    mag_lines = nichols_grid(cl_mags=[-12, -3, 6], cl_phases=[-90])[0]
    check_mag_lines(mag_lines, [-12, -3, 6])


def test_phase_contours_have_requested_closed_loop_phase():
    # On each line arg(G/(1+G)) must equal -270, -90 or -30 deg (mod 360)
    phase_lines = nichols_grid(cl_mags=[-3], cl_phases=[-270, -90, -30])[1]
    check_phase_lines(phase_lines, [-270, -90, -30])


def test_magnitude_labels_match_their_lines():
    mag_lines, _, mag_labels, _ = nichols_grid(
        cl_mags=[-12, -3, 6], cl_phases=[-90])
    for line, label in zip(mag_lines, mag_labels):
        # label value = 20*log10|T| of the corresponding line
        value = np.median(20 * np.log10(np.abs(closed_loop(line))))
        np.testing.assert_allclose(label_number(label), value, rtol=1e-6)


def test_phase_labels_match_their_lines():
    _, phase_lines, _, phase_labels = nichols_grid(
        cl_mags=[-3], cl_phases=[-270, -90, -30])
    for line, label in zip(phase_lines, phase_labels):
        # label value = arg(T) of the corresponding line, modulo 360
        error = phase_error(closed_loop(line), label_number(label))
        np.testing.assert_allclose(error, 0, rtol=0, atol=1e-4)


def test_very_small_closed_loop_gain():
    # -240 dB means |T| = 10**(-240/20) = 1e-12
    mag_lines = nichols_grid(cl_mags=[-240], cl_phases=[-90])[0]
    check_mag_lines(mag_lines, [-240])
    for line in mag_lines:
        # G = T/(1-T) = T to within 1e-12, so open-loop gain is also -240 dB
        y = np.asarray(line.get_ydata(), dtype=float)
        y = y[np.isfinite(y)]
        np.testing.assert_allclose(y, np.full(y.shape, -240.0), rtol=1e-6)


def test_very_large_closed_loop_gain():
    # 120 dB means |T| = 10**(120/20) = 1e6
    mag_lines = nichols_grid(cl_mags=[120], cl_phases=[-90])[0]
    check_mag_lines(mag_lines, [120])


def test_default_grid_returns_matching_lists():
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid()
    assert len(mag_lines) > 0
    assert len(phase_lines) > 0
    assert len(mag_labels) == len(mag_lines)
    assert len(phase_labels) == len(phase_lines)


def test_no_phase_labels_when_disabled():
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=[-3], cl_phases=[-90], label_cl_phases=False)
    assert len(phase_lines) > 0
    assert not any(phase_labels)
    assert len(mag_labels) == len(mag_lines)


def test_default_line_style_is_dotted():
    mag_lines, phase_lines = nichols_grid(cl_mags=[-3], cl_phases=[-90])[:2]
    # Matplotlib reports 'dotted' as ':'
    assert all(line.get_linestyle() == ":" for line in mag_lines + phase_lines)


def test_custom_line_style():
    mag_lines, phase_lines = nichols_grid(
        cl_mags=[-3], cl_phases=[-90], line_style="dashed")[:2]
    # Matplotlib reports 'dashed' as '--'
    assert all(line.get_linestyle() == "--" for line in mag_lines + phase_lines)


def test_uses_current_axes_when_ax_is_none():
    _, ax = plt.subplots()
    result = nichols_grid(cl_mags=[-3], cl_phases=[-90])
    for artist in [item for group in result for item in group]:
        assert artist.axes is ax


def test_uses_given_axes_instead_of_current():
    _, (ax1, ax2) = plt.subplots(1, 2)
    plt.sca(ax2)
    result = nichols_grid(cl_mags=[-3], cl_phases=[-90], ax=ax1)
    for artist in [item for group in result for item in group]:
        assert artist.axes is ax1
    assert len(ax2.lines) == 0
    assert len(ax2.texts) == 0


def test_second_call_on_same_axes_uses_new_values():
    _, ax = plt.subplots()
    nichols_grid(cl_mags=[-12], cl_phases=[-30], ax=ax)
    mag_lines, phase_lines, mag_labels, phase_labels = nichols_grid(
        cl_mags=[6], cl_phases=[-270], ax=ax)
    # Only the new values: |T| = 6 dB and arg(T) = -270 deg
    check_mag_lines(mag_lines, [6])
    check_phase_lines(phase_lines, [-270])
    assert len(mag_labels) == len(mag_lines)
    assert len(phase_labels) == len(phase_lines)
