import numpy as np
import pytest

from control.nichols import n_circles


def _points(phases, **kwargs):
    """All returned points as a flat complex array (independent of layout)."""
    return np.asarray(n_circles(phases, **kwargs), dtype=complex).ravel()


def _phase_error_deg(gol, phase):
    """Wrapped difference between arg(Gol/(1+Gol)) and `phase`, in degrees."""
    gcl = gol / (1.0 + gol)
    return np.degrees(np.angle(gcl * np.exp(-1j * np.radians(phase))))


def test_returns_complex_finite_array():
    result = n_circles([-90.0, -45.0])
    assert isinstance(result, np.ndarray)
    assert np.iscomplexobj(result)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "phase", [-179.0, -150.0, -90.0, -45.0, -10.0, -1.0, 30.0, 90.0, 135.0])
def test_closed_loop_phase_is_the_requested_phase(phase):
    gol = _points([phase])
    assert gol.size > 2
    # arg(Gol / (1 + Gol)) - phase = 0 (mod 360)
    np.testing.assert_allclose(_phase_error_deg(gol, phase), 0.0, atol=1e-6)


@pytest.mark.parametrize("phase", [-150.0, -90.0, -45.0, -10.0, 60.0, 120.0])
def test_points_lie_on_the_analytic_n_circle(phase):
    # With z = x + jy, arg(z/(1+z)) = phi gives
    #   (x + 1/2)^2 + (y - 1/(2 tan phi))^2 = 1/(4 sin^2 phi)
    phi = np.radians(phase)
    center = -0.5 + 0.5j / np.tan(phi)
    radius = 0.5 / abs(np.sin(phi))
    gol = _points([phase])
    np.testing.assert_allclose(np.abs(gol - center), radius, rtol=1e-7)


def test_minus_90_degrees_is_lower_half_of_circle():
    gol = _points([-90.0])
    # Gcl = -jM  ->  Gol = -jM/(1 + jM) = (-M^2 - jM)/(1 + M^2)
    # center = -0.5, radius = 0.5, imaginary part = -M/(1+M^2) < 0
    np.testing.assert_allclose(np.abs(gol + 0.5), 0.5, rtol=1e-7)
    assert np.all(gol.imag < 0)


def test_minus_180_degrees_lies_on_real_axis_between_minus_1_and_0():
    gol = _points([-180.0])
    # Gcl = -M  ->  Gol = -M/(1 + M), which is in (-1, 0) for M > 0
    np.testing.assert_allclose(gol.imag, 0.0, atol=1e-10)
    assert np.all(gol.real > -1.0)
    assert np.all(gol.real < 0.0)


def test_zero_degrees_lies_on_real_axis():
    # Range kept below 0 dB, away from the singularity at Gcl = 1
    gol = _points([0.0], mag_min=-40.0, mag_max=-3.0)
    # Gcl = M  ->  Gol = M/(1 - M), real and positive for 0 < M < 1
    np.testing.assert_allclose(gol.imag, 0.0, atol=1e-10)
    np.testing.assert_allclose(_phase_error_deg(gol, 0.0), 0.0, atol=1e-6)


def test_multiple_phases_each_produce_their_own_contour():
    phases = [-150.0, -90.0, -30.0]
    gol = _points(phases)
    errors = np.abs(np.array([_phase_error_deg(gol, p) for p in phases]))
    # every point belongs to one requested phase
    assert np.all(errors.min(axis=0) < 1e-6)
    # every requested phase has a contour
    assert np.all((errors < 1e-6).sum(axis=1) > 2)


def test_multiple_phases_contain_the_single_phase_contours():
    phases = [-120.0, -60.0]
    combined = _points(phases)
    separate = np.concatenate([_points([p]) for p in phases])
    assert combined.size == separate.size
    np.testing.assert_allclose(
        np.sort_complex(combined), np.sort_complex(separate), rtol=1e-10)


@pytest.mark.parametrize("phase", [-150.0, -90.0, -20.0])
def test_phase_is_periodic_in_360_degrees(phase):
    # exp(j(phi + 360 deg)) = exp(j phi)
    np.testing.assert_allclose(
        _points([phase + 360.0]), _points([phase]), rtol=1e-8)


@pytest.mark.parametrize("phase", [30.0, 90.0, 145.0])
def test_opposite_phases_give_conjugate_contours(phase):
    # Gol(M, -phi) = conj(Gol(M, phi))
    np.testing.assert_allclose(
        _points([-phase]), np.conj(_points([phase])), rtol=1e-10)


def test_array_like_inputs_are_equivalent():
    expected = _points(np.array([-90.0, -45.0]))
    np.testing.assert_allclose(_points([-90.0, -45.0]), expected)
    np.testing.assert_allclose(_points((-90, -45)), expected)


def test_default_magnitude_range_is_minus_40_to_12_db():
    np.testing.assert_allclose(
        _points([-60.0]),
        _points([-60.0], mag_min=-40.0, mag_max=12.0))


@pytest.mark.parametrize(
    "mag_min, mag_max", [(-60.0, -20.0), (-20.0, 6.0), (3.0, 30.0)])
def test_custom_magnitude_range_keeps_constant_phase(mag_min, mag_max):
    gol = _points([-75.0], mag_min=mag_min, mag_max=mag_max)
    assert gol.size > 2
    np.testing.assert_allclose(_phase_error_deg(gol, -75.0), 0.0, atol=1e-6)


# NOT SETTLED: Do mag_min and mag_max bound the closed-loop magnitude |Gcl| or the open-loop magnitude |Gol| of the returned points?
# NOT SETTLED: What is the layout of the returned array: is each phase's contour a row or a column?
