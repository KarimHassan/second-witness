import numpy as np
import pytest

from control.nichols import n_circles


def closed_loop(gol):
    # Given in the docstring: Gcl = Gol / (1 + Gol)
    return gol / (1.0 + gol)


def contour_points(phases, **kwargs):
    # The contours of Gcl are sets of open-loop points Gol where arg(Gcl) is constant.
    # Flattening avoids assuming any particular array layout.
    z = np.asarray(n_circles(phases, **kwargs)).ravel()
    z = z[np.isfinite(z)]
    assert z.size > 0
    return z


def phase_error(gol, phase_deg):
    # Wrapped difference arg(Gcl) - phase, in radians
    return np.angle(closed_loop(gol) * np.exp(-1j * np.radians(phase_deg)))


def test_returns_complex_array():
    result = n_circles([-90.0])
    assert isinstance(result, np.ndarray)
    assert np.iscomplexobj(result)


@pytest.mark.parametrize(
    "phase", [-330.0, -270.0, -210.0, -180.0, -150.0, -90.0, -45.0, -10.0,
              30.0, 90.0, 135.0])
def test_closed_loop_phase_is_constant_and_in_degrees(phase):
    z = contour_points([phase])
    # arg(z / (1 + z)) - phase = 0 (mod 360 deg)
    np.testing.assert_allclose(phase_error(z, phase), 0.0, atol=1e-7)


def test_plus_45_degrees_lies_on_textbook_n_circle():
    z = contour_points([45.0])
    # N = tan(45 deg) = 1; center = -1/2 + j/(2N) = -0.5 + 0.5j
    # radius = sqrt(1/4 + 1/(2N)^2) = sqrt(0.25 + 0.25) = sqrt(0.5)
    np.testing.assert_allclose(np.abs(z - (-0.5 + 0.5j)), np.sqrt(0.5),
                               rtol=1e-7)


def test_minus_45_degrees_lies_on_textbook_n_circle():
    z = contour_points([-45.0])
    # N = tan(-45 deg) = -1; center = -1/2 + j/(2N) = -0.5 - 0.5j
    # radius = sqrt(0.25 + 0.25) = sqrt(0.5)
    np.testing.assert_allclose(np.abs(z - (-0.5 - 0.5j)), np.sqrt(0.5),
                               rtol=1e-7)


def test_minus_90_degrees_is_lower_semicircle():
    z = contour_points([-90.0])
    # Gcl = -jm, so Gol = Gcl/(1 - Gcl) = (-m^2 - jm)/(1 + m^2)
    # Center = -0.5, radius = 0.5, imaginary part < 0
    np.testing.assert_allclose(np.abs(z + 0.5), 0.5, rtol=1e-7)
    assert np.all(z.imag < 0)


def test_minus_180_degrees_is_on_negative_real_axis():
    z = contour_points([-180.0])
    # Gcl = -m, so Gol = -m/(1 + m), which lies in (-1, 0)
    np.testing.assert_allclose(z.imag, 0.0, atol=1e-9)
    assert np.all(z.real > -1.0)
    assert np.all(z.real < 0.0)


def test_multiple_phases_each_produce_a_contour():
    phases = np.array([-150.0, -90.0, -30.0])
    z = contour_points(phases)
    # Every point must match one requested phase, and every phase must appear
    errors = np.abs(np.array([phase_error(z, p) for p in phases]))
    assert np.all(errors.min(axis=0) < 1e-7)
    assert np.all((errors < 1e-7).any(axis=1))


def test_phases_differing_by_360_degrees_give_same_contour():
    # -300 deg + 360 deg = 60 deg
    a = contour_points([-300.0])
    b = contour_points([60.0])
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)


def test_custom_magnitude_range_keeps_requested_phase():
    z = contour_points([-60.0], mag_min=-20.0, mag_max=6.0)
    # arg(z / (1 + z)) = -60 deg
    np.testing.assert_allclose(phase_error(z, -60.0), 0.0, atol=1e-7)


def test_documented_defaults():
    # Signature: mag_min=-40.0, mag_max=12.0
    default = n_circles([-120.0, -60.0])
    explicit = n_circles([-120.0, -60.0], mag_min=-40.0, mag_max=12.0)
    np.testing.assert_allclose(default, explicit)


# NOT SETTLED: "magnitude of the N-circles" could mean closed-loop |Gcl| or open-loop |Gol| of the returned points; which do mag_min and mag_max bound?
# NOT SETTLED: the layout of the returned array is unstated; is it one row per phase, one column per phase, or something else?
