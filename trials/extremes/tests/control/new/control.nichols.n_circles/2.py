import numpy as np
import pytest

from control.nichols import n_circles


def points(result):
    # Flatten, so that no assumption is made about the array layout.
    return np.asarray(result).ravel()


def closed_loop(g):
    # Gcl = Gol / (1 + Gol), as documented
    return g / (1.0 + g)


def assert_phase(g, phase_deg):
    gcl = closed_loop(g)
    # unit phasor of Gcl must equal exp(j*phase)
    expected = np.full(g.shape, np.exp(1j * np.deg2rad(phase_deg)))
    np.testing.assert_allclose(gcl / np.abs(gcl), expected, rtol=1e-6)


def test_returns_nonempty_finite_complex_array():
    g = points(n_circles([-90.0, -45.0]))
    assert g.size > 0
    assert np.iscomplexobj(g)
    assert np.all(np.isfinite(g))


@pytest.mark.parametrize(
    "phase", [-179.0, -150.0, -90.0, -45.0, -10.0, 10.0, 90.0, 135.0])
def test_every_point_has_requested_closed_loop_phase(phase):
    g = points(n_circles([phase]))
    assert g.size > 0
    assert_phase(g, phase)


def test_90_degree_contour_is_circle():
    # Re(Gcl) = 0  ->  x + x^2 + y^2 = 0  ->  |G + 0.5| = 0.5
    g = points(n_circles([90.0]))
    np.testing.assert_allclose(np.abs(g + 0.5), np.full(g.shape, 0.5),
                               rtol=1e-6)


def test_45_degree_contour_is_circle():
    # center = -1/2 + j/(2 tan 45) = -0.5 + 0.5j
    # radius = 1/(2 sin 45) = 1/sqrt(2) = 0.7071067811865476
    g = points(n_circles([45.0]))
    np.testing.assert_allclose(np.abs(g - (-0.5 + 0.5j)),
                               np.full(g.shape, 0.7071067811865476),
                               rtol=1e-6)


def test_multiple_phases_each_produce_a_contour():
    phases = [-120.0, -60.0, 30.0]
    g = points(n_circles(phases))
    gcl = closed_loop(g)
    unit = gcl / np.abs(gcl)
    # distance from each point's phasor to each requested phasor exp(j*phase)
    dist = np.abs(unit[:, None] - np.exp(1j * np.deg2rad(phases))[None, :])
    assert np.all(dist.min(axis=1) < 1e-6)  # no point off the contours
    assert np.all(dist.min(axis=0) < 1e-6)  # no phase missing


def test_phase_is_periodic_in_360_degrees():
    # -60 + 360 = 300 degrees describes the same contour
    np.testing.assert_allclose(points(n_circles([300.0])),
                               points(n_circles([-60.0])), rtol=1e-6)


def test_very_small_magnitudes():
    # -240 dB = 10^(-240/20) = 1e-12;  -220 dB = 10^(-220/20) = 1e-11
    # Here Gol and Gcl differ by about 1e-11 relative, so the bounds hold
    # for either magnitude, and the phase of Gol equals that of Gcl.
    g = points(n_circles([60.0], mag_min=-240.0, mag_max=-220.0))
    assert g.size > 0
    assert np.all(np.abs(g) >= 1e-12 * (1 - 1e-6))
    assert np.all(np.abs(g) <= 1e-11 * (1 + 1e-6))
    # exp(j*60 deg) = 0.5 + 0.8660254037844386j
    np.testing.assert_allclose(
        g / np.abs(g), np.full(g.shape, 0.5 + 0.8660254037844386j),
        rtol=1e-6)


def test_very_small_phase():
    # Im(Gcl)/Re(Gcl) = tan(phase)  ->  y = tan(phase) * (x + x^2 + y^2)
    # tan(1e-10 deg) = 1e-10 * pi/180 = 1.7453292519943295e-12
    g = points(n_circles([1e-10], mag_min=-40.0, mag_max=-20.0))
    assert g.size > 0
    expected_imag = 1.7453292519943295e-12 * (g.real + np.abs(g) ** 2)
    np.testing.assert_allclose(g.imag, expected_imag, rtol=1e-6)
    assert np.all(g.real > 0)


def test_second_call_with_modified_phase_array():
    phases = np.array([-45.0])
    first = points(n_circles(phases)).copy()
    assert_phase(first, -45.0)

    phases[0] = -120.0
    second = points(n_circles(phases))
    assert_phase(second, -120.0)
    np.testing.assert_allclose(second, points(n_circles([-120.0])), rtol=1e-6)


def test_second_call_with_changed_magnitude_range():
    n_circles([60.0])
    # -240 dB = 1e-12, -220 dB = 1e-11
    second = points(n_circles([60.0], mag_min=-240.0, mag_max=-220.0))
    assert np.all(np.abs(second) <= 1e-11 * (1 + 1e-6))
    assert np.all(np.abs(second) >= 1e-12 * (1 - 1e-6))


def test_input_phases_not_modified():
    phases = np.array([-90.0, -30.0])
    n_circles(phases)
    np.testing.assert_array_equal(phases, np.array([-90.0, -30.0]))


# NOT SETTLED: whether mag_min and mag_max limit the closed-loop |Gcl| or the open-loop |Gol| is not stated; which magnitude do they bound?
