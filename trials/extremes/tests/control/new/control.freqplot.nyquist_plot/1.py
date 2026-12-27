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


def points(entry):
    """Finite complex points drawn by one element of cplt.lines."""
    artists = entry if isinstance(entry, (list, tuple)) else [entry]
    data = [np.asarray(a.get_xdata(), dtype=float)
            + 1j * np.asarray(a.get_ydata(), dtype=float) for a in artists]
    z = np.concatenate(data) if data else np.array([], dtype=complex)
    return z[np.isfinite(z)]


def by_real(z):
    z = np.asarray(z)
    return z[np.argsort(z.real)]


OMEGA = [0.5, 1.0, 2.0]

# 1/(1 + jw) = (1 - jw)/(1 + w^2)
UNIT_LAG = np.array([
    0.8 - 0.4j,   # w=0.5: (1 - 0.5j)/1.25
    0.5 - 0.5j,   # w=1:   (1 - 1j)/2
    0.2 - 0.4j,   # w=2:   (1 - 2j)/5
])


@pytest.mark.parametrize("gain, limit", [
    (1.0, 20),     # ordinary
    (1e-12, 20),   # very small result
    (1e12, 1e13),  # very large result, limit raised so nothing is rescaled
])
def test_primary_and_mirror_curves_follow_frequency_response(gain, limit):
    sys = ct.tf([gain], [1, 1])
    cplt = nyquist_plot(sys, omega=OMEGA, max_curve_magnitude=limit, arrows=0)
    expected = gain * UNIT_LAG  # gain/(1 + jw)
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 0])), by_real(expected), rtol=1e-6)
    # mirror image is the reflection about the real axis
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 2])), by_real(expected.conj()),
        rtol=1e-6)
    assert points(cplt.lines[0, 1]).size == 0
    assert points(cplt.lines[0, 3]).size == 0


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_time_units_do_not_change_curve(scale):
    # scale/(s + scale) at w = scale*v equals 1/(1 + jv); use zpk-free tf
    # A very slow pole lies "near the imaginary axis", so indentation is off
    sys = ct.tf([scale], [1, scale])
    omega = [scale * w for w in OMEGA]
    cplt = nyquist_plot(sys, omega=omega, indent_direction='none', arrows=0)
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 0])), by_real(UNIT_LAG), rtol=1e-6)


def test_discrete_time_uses_unit_circle_mapping():
    sys = ct.tf([1], [1, -0.5], 0.1)
    omega = np.array([1.0, 5.0, 10.0])  # all below pi/0.1 = 31.4
    cplt = nyquist_plot(sys, omega=omega, arrows=0)
    expected = 1 / (np.exp(1j * omega * 0.1) - 0.5)  # z = exp(j w dt)
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 0])), by_real(expected), rtol=1e-6)


def test_second_call_with_new_frequencies():
    sys = ct.tf([1], [1, 1])
    nyquist_plot(sys, omega=OMEGA, arrows=0)
    plt.close("all")
    cplt = nyquist_plot(sys, omega=[3.0, 4.0, 7.0], arrows=0)
    expected = np.array([
        0.1 - 0.3j,           # w=3: (1 - 3j)/10
        1 / 17 - 4j / 17,     # w=4: (1 - 4j)/17
        0.02 - 0.14j,         # w=7: (1 - 7j)/50
    ])
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 0])), by_real(expected), rtol=1e-6)


def test_lines_shape_single_system():
    cplt = nyquist_plot(ct.tf([1], [1, 1]))
    assert cplt.lines.shape == (1, 4)  # (nsys=1, 4 segment types)


def test_lines_shape_list_of_systems():
    cplt = nyquist_plot([ct.tf([1], [1, 1]), ct.tf([2], [1, 3])])
    assert cplt.lines.shape == (2, 4)  # (nsys=2, 4 segment types)


def test_plot_uses_given_axes():
    fig, ax = plt.subplots()
    cplt = nyquist_plot(ct.tf([1], [1, 1]), ax=ax)
    assert cplt.figure is fig
    assert np.asarray(cplt.axes).ravel()[0] is ax


def test_response_data_input_gives_same_curve():
    response = ct.nyquist_response(ct.tf([1], [1, 1]), omega=OMEGA)
    cplt = nyquist_plot(response, arrows=0)
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 0])), by_real(UNIT_LAG), rtol=1e-6)


def test_large_curve_is_restricted_and_second_call_raises_limit():
    sys = ct.tf([100], [1, 1])  # |G(j0.01)| is about 100 > 20
    omega = np.logspace(-2, 3, 500)
    cplt = nyquist_plot(sys, omega=omega, arrows=0)
    unscaled = points(cplt.lines[0, 0])
    scaled = points(cplt.lines[0, 1])
    assert scaled.size > 0
    assert np.all(np.abs(unscaled) <= 20 * (1 + 1e-9))
    # default offset 0.02: at most 20*(1 + 0.02) = 20.4
    assert np.all(np.abs(scaled) <= 20.4 * (1 + 1e-9))
    # unscaled points are on the true locus: circle centre 50, radius 50
    np.testing.assert_allclose(np.abs(unscaled - 50), 50, rtol=1e-6)

    plt.close("all")
    cplt = nyquist_plot(sys, omega=omega, max_curve_magnitude=1000, arrows=0)
    assert points(cplt.lines[0, 1]).size == 0
    np.testing.assert_allclose(
        by_real(points(cplt.lines[0, 0])),
        by_real(100 / (1 + 1j * omega)), rtol=1e-6)


def test_return_contour_is_imaginary_axis_without_axis_poles():
    count, contour = nyquist_plot(
        ct.tf([1], [1, 1]), omega=OMEGA, plot=False, return_contour=True)
    assert count == 0  # stable open loop, |G| <= 1, -1 is not encircled
    np.testing.assert_allclose(
        contour, [0.5j, 1j, 2j], rtol=1e-6)  # s = j*w


def test_encirclement_count_changes_with_gain():
    # 1 + k/(s+1)^3 = 0 is stable for k < 8, has 2 RHP roots for k > 8
    den = [1, 3, 3, 1]
    low, _ = nyquist_plot(ct.tf([2], den), plot=False, return_contour=True)
    high, _ = nyquist_plot(ct.tf([10], den), plot=False, return_contour=True)
    assert low == 0        # k=2 < 8: Z - P = 0 - 0
    assert abs(high) == 2  # k=10 > 8: |Z - P| = |2 - 0|


# LOOKS WRONG: `mt_circles` is described as sensitivity and `ms_circles` as complementary sensitivity, I would expect the reverse, since M_s is the sensitivity peak and M_t the complementary sensitivity peak.
# LOOKS WRONG: `plot` is said to make the function return (counts, contours), I would expect contours only when `return_contour` is True, since `return_contour` is documented as the switch for returning the contour.
# LOOKS WRONG: `blend_fraction` is said to start rescaling at that fraction of `max_curve_magnitude` (0.15*20 = 3), I would expect it to start at (1 - 0.15)*20 = 17, since only large portions need rescaling.
# LOOKS WRONG: `primary_style` default is said to come from `config.defaults['nyquist.mirror_style']`, I would expect `nyquist.primary_style`, since the mirror setting holds different styles.
# LOOKS WRONG: `max_curve_offset` is said to be set by `config.defaults['nyquist.max_curve_magnitude']`, I would expect `nyquist.max_curve_offset`, since the former is the magnitude limit itself.
# NOT SETTLED: the sign of the encirclement count, is a clockwise encirclement of -1 counted as positive or negative?
