import matplotlib

matplotlib.use("Agg")

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D

import control as ct
from control.freqplot import nyquist_plot


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def segment(cplt, i, k):
    item = cplt.lines[i, k]
    if item is None:
        return []
    if isinstance(item, Line2D):
        return [item]
    return list(item)


def points(cplt, i, k):
    chunks = [
        np.asarray(line.get_xdata(), dtype=float)
        + 1j * np.asarray(line.get_ydata(), dtype=float)
        for line in segment(cplt, i, k)
    ]
    if not chunks:
        return np.array([], dtype=complex)
    z = np.concatenate(chunks)
    return z[np.isfinite(z)]


def legend_texts(cplt):
    if cplt.legend is None:
        return []
    return [
        text.get_text()
        for legend in np.asarray(cplt.legend, dtype=object).ravel()
        if legend is not None
        for text in legend.get_texts()
    ]


def legacy(sys, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nyquist_plot(sys, return_contour=True, plot=False, **kwargs)


OMEGA = np.array([0.5, 1.0, 2.0])
# 1/(1 + jw):
#   w=0.5: (1 - 0.5j)/1.25 = 0.8 - 0.4j
#   w=1:   (1 - 1j)/2      = 0.5 - 0.5j
#   w=2:   (1 - 2j)/5      = 0.2 - 0.4j
FIRST_ORDER = np.array([0.8 - 0.4j, 0.5 - 0.5j, 0.2 - 0.4j])


def test_return_object_shape_and_members():
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=OMEGA)
    assert cplt.lines.shape == (1, 4)  # nsys=1, four segment types
    assert np.asarray(cplt.axes).ndim == 2
    assert cplt.figure is np.asarray(cplt.axes)[0, 0].figure


def test_primary_and_mirror_values():
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=OMEGA)
    np.testing.assert_allclose(points(cplt, 0, 0), FIRST_ORDER, rtol=1e-6)
    # mirror image is the complex conjugate
    np.testing.assert_allclose(
        points(cplt, 0, 2), np.conj(FIRST_ORDER), rtol=1e-6)
    assert points(cplt, 0, 1).size == 0  # max |G| < 1, nothing is scaled
    assert points(cplt, 0, 3).size == 0


def test_very_small_gain():
    cplt = nyquist_plot(ct.tf([1e-12], [1, 1]), omega=OMEGA)
    # 1e-12 * 1/(1 + jw)
    np.testing.assert_allclose(
        points(cplt, 0, 0), 1e-12 * FIRST_ORDER, rtol=1e-6)
    np.testing.assert_allclose(
        points(cplt, 0, 2), 1e-12 * np.conj(FIRST_ORDER), rtol=1e-6)


def test_very_large_gain():
    cplt = nyquist_plot(
        ct.tf([1e12], [1, 1]), omega=OMEGA, max_curve_magnitude=1e15)
    # 1e12 * 1/(1 + jw), all below the 1e15 limit
    np.testing.assert_allclose(
        points(cplt, 0, 0), 1e12 * FIRST_ORDER, rtol=1e-6)


def test_very_high_frequency_units():
    cplt = nyquist_plot(ct.tf([1e12], [1, 1e12]), omega=1e12 * OMEGA)
    # 1e12/(j w 1e12 + 1e12) = 1/(1 + jw)
    np.testing.assert_allclose(points(cplt, 0, 0), FIRST_ORDER, rtol=1e-6)


def test_very_low_frequency_units():
    cplt = nyquist_plot(
        ct.tf([1e-12], [1, 1e-12]), omega=1e-12 * OMEGA, indent_radius=1e-18)
    # 1e-12/(j w 1e-12 + 1e-12) = 1/(1 + jw)
    np.testing.assert_allclose(points(cplt, 0, 0), FIRST_ORDER, rtol=1e-6)


@pytest.mark.parametrize("dt, timebase", [(True, 1.0), (0.1, 0.1)])
def test_discrete_time_values(dt, timebase):
    omega = np.array([0.5, 1.0, 2.0]) / timebase  # below pi/dt
    cplt = nyquist_plot(ct.tf([1], [1, -0.5], dt), omega=omega)
    # G(z) = 1/(z - 0.5), z = exp(j w dt)
    expected = 1 / (np.exp(1j * omega * timebase) - 0.5)
    np.testing.assert_allclose(points(cplt, 0, 0), expected, rtol=1e-6)


def test_two_element_omega_equals_omega_limits():
    sys = ct.tf([1], [1, 1])
    a = points(nyquist_plot(sys, omega=[1, 100]), 0, 0)
    plt.close("all")
    b = points(nyquist_plot(sys, omega_limits=[1, 100]), 0, 0)
    np.testing.assert_allclose(a, b, rtol=1e-12)
    # G(j1) = 0.5 - 0.5j; G(j100) = (1 - 100j)/10001
    np.testing.assert_allclose(
        a[[0, -1]], [0.5 - 0.5j, (1 - 100j) / 10001], rtol=1e-6)


def test_omega_num_sets_number_of_samples():
    _, contour = legacy(
        ct.tf([1], [1, 1]), omega_limits=[1, 100], omega_num=37)
    assert len(contour) == 37


def test_max_curve_magnitude_limits_curve():
    omega = np.logspace(-2, 3, 500)
    cplt = nyquist_plot(
        ct.tf([100], [1, 1]), omega=omega, max_curve_magnitude=20)
    assert points(cplt, 0, 1).size > 0
    assert points(cplt, 0, 3).size > 0
    assert np.all(np.abs(points(cplt, 0, 0)) <= 20 * (1 + 1e-9))
    for k in range(4):
        # limit 20 plus offset 0.02 * 20 = 20.4
        assert np.all(np.abs(points(cplt, 0, k)) <= 20.4 * (1 + 1e-9))
    # G(j1000) = 100/(1 + 1000j), magnitude about 0.1, left unscaled
    expected = 100 / (1 + 1000j)
    assert np.min(np.abs(points(cplt, 0, 0) - expected)) < 1e-8


def test_second_call_with_new_max_curve_magnitude():
    sys = ct.tf([10], [1, 1])
    first = nyquist_plot(sys, omega=OMEGA, max_curve_magnitude=2)
    assert points(first, 0, 1).size > 0
    plt.close("all")
    second = nyquist_plot(sys, omega=OMEGA, max_curve_magnitude=100)
    # 10 * 1/(1 + jw)
    np.testing.assert_allclose(
        points(second, 0, 0), 10 * FIRST_ORDER, rtol=1e-6)
    assert points(second, 0, 1).size == 0


def test_second_call_with_new_omega():
    sys = ct.tf([1], [1, 1])
    nyquist_plot(sys, omega=OMEGA)
    plt.close("all")
    cplt = nyquist_plot(sys, omega=np.array([3.0, 4.0, 7.0]))
    # (1 - jw)/(1 + w^2): 1+9=10, 1+16=17, 1+49=50
    expected = [(1 - 3j) / 10, (1 - 4j) / 17, (1 - 7j) / 50]
    np.testing.assert_allclose(points(cplt, 0, 0), expected, rtol=1e-6)


def test_default_line_styles():
    cplt = nyquist_plot(
        ct.tf([100], [1, 1]), omega=np.logspace(-2, 3, 200))
    for k, style in enumerate(["-", "-.", "--", ":"]):
        lines = segment(cplt, 0, k)
        assert lines
        assert all(line.get_linestyle() == style for line in lines)


def test_mirror_style_false_omits_mirror():
    cplt = nyquist_plot(
        ct.tf([1], [1, 1]), omega=OMEGA, mirror_style=False)
    assert points(cplt, 0, 2).size == 0
    assert points(cplt, 0, 3).size == 0
    np.testing.assert_allclose(points(cplt, 0, 0), FIRST_ORDER, rtol=1e-6)


def test_line_keywords_are_passed_to_matplotlib():
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=OMEGA, linewidth=3.5)
    assert all(line.get_linewidth() == 3.5 for line in segment(cplt, 0, 0))


def test_multiple_systems_and_labels():
    systems = [ct.tf([1], [1, 1]), ct.tf([2], [1, 1])]
    cplt = nyquist_plot(systems, omega=OMEGA, label=["one", "two"])
    assert cplt.lines.shape == (2, 4)
    np.testing.assert_allclose(points(cplt, 0, 0), FIRST_ORDER, rtol=1e-6)
    # gain 2 doubles the response
    np.testing.assert_allclose(
        points(cplt, 1, 0), 2 * FIRST_ORDER, rtol=1e-6)
    assert legend_texts(cplt) == ["one", "two"]


def test_single_system_has_no_legend():
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=OMEGA)
    assert legend_texts(cplt) == []


def test_response_data_input():
    response = ct.nyquist_response(ct.tf([1], [1, 1]), omega=OMEGA)
    cplt = nyquist_plot(response)
    np.testing.assert_allclose(points(cplt, 0, 0), FIRST_ORDER, rtol=1e-6)


def test_given_axes_are_used():
    fig, ax = plt.subplots()
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=OMEGA, ax=ax)
    assert cplt.figure is fig
    assert np.asarray(cplt.axes)[0, 0] is ax


def test_title_is_set():
    cplt = nyquist_plot(ct.tf([1], [1, 1]), omega=OMEGA, title="My title")
    found = [t.get_text() for t in cplt.figure.texts]
    found += [ax.get_title() for ax in cplt.figure.axes]
    assert "My title" in found


def test_label_freq():
    sys = ct.tf([1], [1, 1])
    plain = nyquist_plot(sys, omega=OMEGA)
    assert len(np.asarray(plain.axes)[0, 0].texts) == 0
    plt.close("all")
    labeled = nyquist_plot(sys, omega=OMEGA, label_freq=1)
    assert len(np.asarray(labeled.axes)[0, 0].texts) > 0


def test_unit_circle_is_drawn():
    cplt = nyquist_plot(
        ct.tf([0.5], [1, 1]), omega=OMEGA, unit_circle=True)
    ax = np.asarray(cplt.axes)[0, 0]
    on_circle = [
        line for line in ax.lines
        if len(line.get_xdata()) > 10 and np.allclose(
            np.hypot(np.asarray(line.get_xdata(), dtype=float),
                     np.asarray(line.get_ydata(), dtype=float)), 1)
    ]
    circles = [
        p for p in ax.patches
        if isinstance(p, matplotlib.patches.Circle) and p.get_radius() == 1
    ]
    assert on_circle or circles


@pytest.mark.parametrize("gain, unstable", [(1, 0), (100, 2)])
def test_encirclement_count(gain, unstable):
    # closed loop: s^3 + 6s^2 + 11s + (6 + gain)
    # Routh: stable iff 6*11 = 66 > 6 + gain; gain=100 gives 2 RHP roots
    sys = ct.zpk([], [-1, -2, -3], gain=gain)
    omega = np.concatenate([[0], np.logspace(-3, 4, 4000)])
    count, _ = legacy(sys, omega=omega)
    assert abs(count) == unstable


def test_encirclement_count_very_large_gain():
    # 66 < 6 + 1e12, so 2 closed-loop poles are in the right half plane
    sys = ct.zpk([], [-1, -2, -3], gain=1e12)
    omega = np.concatenate([[0], np.logspace(-3, 7, 8000)])
    count, _ = legacy(sys, omega=omega)
    assert abs(count) == 2


def test_contour_without_axis_poles_is_imaginary_axis():
    _, contour = legacy(ct.tf([1], [1, 1]), omega=OMEGA)
    np.testing.assert_allclose(contour, 1j * OMEGA, rtol=1e-12)


@pytest.mark.parametrize("direction, sign", [("right", 1), ("left", -1)])
def test_indentation_direction(direction, sign):
    omega = np.concatenate([[0], np.logspace(-3, 1, 500)])
    _, contour = legacy(
        ct.tf([1], [1, 1, 0]), omega=omega,
        indent_radius=0.1, indent_direction=direction)
    contour = np.asarray(contour)
    near = contour[np.abs(contour.imag) < 0.099]
    assert near.size > 0
    # semicircle of radius 0.1 around the pole at the origin
    np.testing.assert_allclose(np.abs(near), 0.1, rtol=1e-6)
    assert np.all(sign * near.real > 0)


def test_indentation_none():
    _, contour = legacy(
        ct.tf([1], [1, 1, 0]), omega=np.logspace(-2, 1, 100),
        indent_direction="none")
    assert np.all(np.asarray(contour).real == 0)


# LOOKS WRONG: `mt_circles` draws magnitudes of sensitivity and `ms_circles` of complementary sensitivity, I would expect the reverse, since M_t conventionally denotes complementary sensitivity T and M_s sensitivity S.
# LOOKS WRONG: `plot`, if given, returns (counts, contours), I would expect the contour only when `return_contour` is True, since `return_contour` is described as the switch that returns it.
# LOOKS WRONG: `max_curve_offset` default is set by `nyquist.max_curve_magnitude`, I would expect `nyquist.max_curve_offset`, since the former is the magnitude limit (20, not 0.02).
# LOOKS WRONG: `primary_style` default is determined by `nyquist.mirror_style`, I would expect `nyquist.primary_style`, since the two have different defaults.
# LOOKS WRONG: `omega_limits` is in Hz if `Hz=True`, I would expect rad/s only, since `Hz` is not a documented parameter of this function and `omega` is given in rad/sec.
# NOT SETTLED: the sign of the encirclement count, is a clockwise encirclement of -1 counted as positive (so that Z = N + P)?
