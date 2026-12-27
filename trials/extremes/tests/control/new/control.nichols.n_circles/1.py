import numpy as np
import pytest

from control.nichols import n_circles


def _points(phases, **kwargs):
    """Return all contour points as a flat complex array."""
    result = np.asarray(n_circles(phases, **kwargs))
    assert np.iscomplexobj(result)
    assert result.size > 0
    assert np.all(np.isfinite(result))
    return result.ravel()


def _closed_loop_direction(gol):
    """Unit phasor of Gcl = Gol/(1+Gol)."""
    gcl = gol / (1 + gol)
    return gcl / np.abs(gcl)


@pytest.mark.parametrize("phase", [-150.0, -90.0, -30.0, 10.0, 45.0, 120.0])
def test_points_have_requested_closed_loop_phase(phase):
    z = _points([phase])
    # expected direction = exp(j * phase * pi/180)
    expected = np.full(z.shape, np.exp(1j * phase * np.pi / 180))
    np.testing.assert_allclose(_closed_loop_direction(z), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "phase, center, radius",
    [
        # N-circle: center = -1/2 + j/(2 tan(a)), radius = 1/(2 |sin(a)|)
        # a=45: center = -0.5 + 0.5j, radius = 1/(2*0.70710678) = 0.70710678
        (45.0, -0.5 + 0.5j, np.sqrt(0.5)),
        # a=-90: center = -0.5 + 0j, radius = 1/(2*1) = 0.5
        (-90.0, -0.5 + 0.0j, 0.5),
        # a=30: center = -0.5 + j*sqrt(3)/2, radius = 1/(2*0.5) = 1
        (30.0, -0.5 + 0.5j * np.sqrt(3), 1.0),
        # a=135: center = -0.5 - 0.5j, radius = 0.70710678
        (135.0, -0.5 - 0.5j, np.sqrt(0.5)),
    ],
)
def test_points_lie_on_analytic_n_circle(phase, center, radius):
    z = _points([phase])
    np.testing.assert_allclose(
        np.abs(z - center), np.full(z.shape, radius), rtol=1e-6)


def test_multiple_phases_are_all_represented():
    phases = np.array([-120.0, -60.0, 20.0])
    z = _points(phases)
    # expected directions = exp(j * phases * pi/180)
    expected = np.exp(1j * phases * np.pi / 180)
    distance = np.abs(_closed_loop_direction(z)[:, None] - expected[None, :])
    # every point belongs to a requested phase
    assert np.all(distance.min(axis=1) < 1e-6)
    # every requested phase has points
    assert np.all(distance.min(axis=0) < 1e-6)


def test_very_small_magnitudes():
    z = _points([60.0], mag_min=-260.0, mag_max=-240.0)
    # |1 + Gol| = 1 to within 1e-12, so |Gol| and |Gcl| agree here
    # smallest magnitude = 10**(-260/20) = 1e-13
    np.testing.assert_allclose(np.abs(z).min(), 1e-13, rtol=1e-6)
    # largest magnitude = 10**(-240/20) = 1e-12
    np.testing.assert_allclose(np.abs(z).max(), 1e-12, rtol=1e-6)
    # Gol = Gcl to within 1e-12, so arg(Gol) = 60 deg
    expected = np.full(z.shape, np.exp(1j * np.pi / 3))
    np.testing.assert_allclose(z / np.abs(z), expected, rtol=1e-6)


def test_very_small_phase():
    z = _points([1e-10], mag_min=-40.0, mag_max=-6.0)
    gcl = z / (1 + z)
    # phase = 1e-10 deg * pi/180 = 1.745329e-12 rad
    expected = np.full(z.shape, 1e-10 * np.pi / 180)
    np.testing.assert_allclose(np.angle(gcl), expected, rtol=1e-6)


def test_second_call_after_changing_phases_in_place():
    phases = np.array([-45.0])
    first = _points(phases).copy()
    phases[0] = -135.0
    second = _points(phases)
    # expected direction = exp(-j*135*pi/180)
    expected = np.full(second.shape, np.exp(-1j * 3 * np.pi / 4))
    np.testing.assert_allclose(
        _closed_loop_direction(second), expected, rtol=1e-6)
    assert not np.allclose(first, second)


def test_second_call_after_changing_magnitude_range():
    _points([60.0], mag_min=-40.0, mag_max=-20.0)
    z = _points([60.0], mag_min=-260.0, mag_max=-240.0)
    # new limits: 10**(-260/20) = 1e-13 and 10**(-240/20) = 1e-12
    np.testing.assert_allclose(np.abs(z).min(), 1e-13, rtol=1e-6)
    np.testing.assert_allclose(np.abs(z).max(), 1e-12, rtol=1e-6)


# NOT SETTLED: whether mag_min and mag_max bound |Gcl| or the magnitude of the returned open-loop points; which quantity do they limit?
# NOT SETTLED: the layout of the returned array is not stated; is it one row per phase, one column per phase, or a flat sequence?
