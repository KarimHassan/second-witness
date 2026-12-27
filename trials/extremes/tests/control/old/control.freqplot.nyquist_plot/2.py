import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import control as ct
from control.freqplot import nyquist_plot


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def artists(entry):
    """Return the Line2D objects stored in one element of cplt.lines."""
    if entry is None:
        return []
    if isinstance(entry, (list, tuple, np.ndarray)):
        return [line for item in entry for line in artists(item)]
    return [entry]


def points(entry):
    """Return the finite plotted points of one element as complex numbers."""
    values = [
        np.asarray(line.get_xdata(), dtype=float)
        + 1j * np.asarray(line.get_ydata(), dtype=float)
        for line in artists(entry)
    ]
    if not values:
        return np.array([], dtype=complex)
    z = np.concatenate(values)
    return z[np.isfinite(z)]


def stable_system():
    # G(s) = 1/((s+1)(s+2)(s+3)), so the largest magnitude is G(0) = 1/6
    return ct.zpk([], [-1, -2, -3], 1)


def test_single_system_lines_shape():
    cplt = nyquist_plot(stable_system())
    # one system and four segment types
    assert cplt.lines.shape == (1, 4)


def test_list_of_systems_lines_shape():
    cplt = nyquist_plot([stable_system(), ct.tf([1], [1, 1])])
    # two systems and four segment types
    assert cplt.lines.shape == (2, 4)


def test_primary_curve_matches_frequency_response():
    omega = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=omega)
    z = points(cplt.lines[0, 0])
    # G(jw) = 1/(1 + jw) = (1 - jw)/(1 + w^2)
    expected = (1 - 1j * omega) / (1 + omega**2)
    np.testing.assert_allclose(z, expected, rtol=1e-6)


def test_mirror_curve_is_conjugate_of_primary():
    omega = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=omega)
    z = points(cplt.lines[0, 2])
    # G(-jw) = conj(G(jw)) = (1 + jw)/(1 + w^2)
    expected = (1 + 1j * omega) / (1 + omega**2)
    np.testing.assert_allclose(
        np.sort_complex(z), np.sort_complex(expected), rtol=1e-6)


def test_mirror_style_false_omits_mirror():
    cplt = nyquist_plot(stable_system(), mirror_style=False)
    # "If False then omit completely": no points in either mirror segment
    assert points(cplt.lines[0, 2]).size == 0
    assert points(cplt.lines[0, 3]).size == 0
    assert points(cplt.lines[0, 0]).size > 0


def test_default_line_styles():
    cplt = nyquist_plot(ct.tf([100], [1, 1]))
    # documented defaults: primary ['-', '-.'], mirror ['--', ':']
    for column, style in enumerate(["-", "-.", "--", ":"]):
        lines = artists(cplt.lines[0, column])
        assert lines
        assert all(line.get_linestyle() == style for line in lines)


def test_large_curve_is_restricted_and_split():
    cplt = nyquist_plot(
        ct.tf([100], [1, 1]), omega=np.logspace(-2, 2, 400),
        max_curve_magnitude=20, max_curve_offset=0.02)
    unscaled = points(cplt.lines[0, 0])
    scaled = points(cplt.lines[0, 1])
    assert unscaled.size > 0
    assert scaled.size > 0
    # unscaled points cannot exceed max_curve_magnitude = 20
    assert np.max(np.abs(unscaled)) <= 20 * (1 + 1e-6)
    # scaled points: 20 plus the offset 0.02 * 20 = 20.4
    assert np.max(np.abs(scaled)) <= 20.4 * (1 + 1e-6)


def test_small_curve_has_no_scaled_portion():
    cplt = nyquist_plot(stable_system())
    # |G| <= 1/6, far below the default maximum of 20
    assert points(cplt.lines[0, 1]).size == 0
    assert points(cplt.lines[0, 3]).size == 0


def test_return_contour_without_indentation():
    omega = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    count, contour = nyquist_plot(
        stable_system(), omega=omega, return_contour=True)
    assert count == 0  # stable open loop and stable closed loop
    # contour is s = jw along the positive imaginary axis
    np.testing.assert_allclose(contour, 1j * omega, rtol=1e-12)


def test_two_element_omega_list_sets_limits():
    _, contour = nyquist_plot(
        stable_system(), omega=[0.1, 10], plot=False, return_contour=True)
    # limits are 0.1 and 10 rad/s on the imaginary axis
    assert np.min(contour.imag) == pytest.approx(0.1)
    assert np.max(contour.imag) == pytest.approx(10)
    np.testing.assert_allclose(contour.real, 0, atol=1e-12)


def test_omega_num_sets_number_of_samples():
    _, contour = nyquist_plot(
        stable_system(), omega_limits=[0.1, 10], omega_num=37,
        plot=False, return_contour=True)
    assert len(contour) == 37  # omega_num samples


def test_plot_false_draws_nothing():
    nyquist_plot(stable_system(), plot=False, return_contour=True)
    assert all(not ax.lines for num in plt.get_fignums()
               for ax in plt.figure(num).axes)


def test_unstable_closed_loop_encirclement_magnitude():
    count, _ = nyquist_plot(
        ct.zpk([], [-1, -2, -3], 100), plot=False, return_contour=True)
    # 1 + G = 0 gives s^3 + 6s^2 + 11s + 106 = 0.  Routh: 6*11 = 66 < 106,
    # so there are two right half plane roots; P = 0, hence |N| = 2
    assert abs(count) == 2


def test_counts_for_list_of_systems():
    counts, contours = nyquist_plot(
        [stable_system(), ct.zpk([], [-1, -2, -3], 100)],
        plot=False, return_contour=True)
    assert len(counts) == 2
    assert len(contours) == 2
    assert counts[0] == 0       # 6*11 = 66 > 6 + 1 = 7, stable
    assert abs(counts[1]) == 2  # 66 < 106, two unstable roots


@pytest.mark.parametrize("direction, sign", [("right", 1), ("left", -1)])
def test_indentation_direction_and_radius(direction, sign):
    _, contour = nyquist_plot(
        ct.tf([1], [1, 1, 0]), plot=False, return_contour=True,
        indent_direction=direction, indent_radius=0.1,
        warn_encirclements=False)
    offsets = sign * contour.real
    # semicircle of radius 0.1 around the pole at the origin
    assert np.max(offsets) == pytest.approx(0.1, rel=1e-2)
    assert np.min(offsets) >= -1e-12


def test_indent_direction_none():
    _, contour = nyquist_plot(
        ct.tf([1], [1, 1, 0]), omega=[0.01, 10], plot=False,
        return_contour=True, indent_direction="none",
        warn_encirclements=False)
    # no indentation: every point stays on the imaginary axis
    np.testing.assert_allclose(contour.real, 0, atol=1e-12)


def test_discrete_time_contour_on_unit_circle():
    sys = ct.tf([0.5], [1, -0.5], True)
    count, contour = nyquist_plot(sys, plot=False, return_contour=True)
    # z = exp(jw), 0 <= w <= pi: unit magnitude, upper half plane
    np.testing.assert_allclose(np.abs(contour), 1, rtol=1e-9)
    assert np.min(contour.imag) >= -1e-9
    # 1 + 0.5/(z - 0.5) = 0 gives z = 0, which is stable
    assert count == 0


def test_response_data_input():
    omega = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    response = ct.nyquist_response(ct.tf([1], [1, 1]), omega=omega)
    cplt = nyquist_plot(response)
    # G(jw) = (1 - jw)/(1 + w^2)
    expected = (1 - 1j * omega) / (1 + omega**2)
    np.testing.assert_allclose(points(cplt.lines[0, 0]), expected, rtol=1e-6)


def test_unit_circle_is_drawn():
    cplt = nyquist_plot(stable_system(), unit_circle=True)
    found = False
    for line in cplt.axes[0, 0].lines:
        z = (np.asarray(line.get_xdata(), dtype=float)
             + 1j * np.asarray(line.get_ydata(), dtype=float))
        # every point of the unit circle has magnitude 1
        if z.size > 10 and np.allclose(np.abs(z), 1):
            found = True
    assert found


def test_uses_given_axes():
    fig, ax = plt.subplots()
    cplt = nyquist_plot(stable_system(), ax=ax)
    assert cplt.axes[0, 0] is ax
    assert cplt.figure is fig


def test_labels_appear_in_legend():
    cplt = nyquist_plot(
        [stable_system(), ct.tf([1], [1, 1])], label=["first", "second"])
    texts = [t.get_text() for t in cplt.legend[0, 0].get_texts()]
    assert texts == ["first", "second"]


def test_keyword_line_properties_are_applied():
    cplt = nyquist_plot(stable_system(), linewidth=3.5)
    lines = artists(cplt.lines[0, 0])
    assert lines
    assert all(line.get_linewidth() == 3.5 for line in lines)


# LOOKS WRONG: mt_circles is "magnitudes of sensitivity" and ms_circles "complementary sensitivity", I would expect the reverse, since M_s conventionally denotes sensitivity and M_t complementary sensitivity.
# LOOKS WRONG: max_curve_offset is set by config.defaults['nyquist.max_curve_magnitude'], I would expect 'nyquist.max_curve_offset', since the stated key belongs to another parameter.
# LOOKS WRONG: primary_style default is set by config.defaults['nyquist.mirror_style'], I would expect 'nyquist.primary_style', since mirror_style controls the mirror curve.
# LOOKS WRONG: omega_limits are in Hz "if Hz=True", I would expect no such condition or a documented Hz parameter, since none appears in the signature or parameter list.
# NOT SETTLED: the sign of the encirclement count is not stated; is a positive count clockwise or counterclockwise encirclement of -1?
# NOT SETTLED: plot says legacy values are (counts, contours) while return_contour gates the contour; does plot=False with return_contour unset return counts alone or both?
