import numpy as np
import pytest

from fluids.atmosphere import airmass

R_EARTH = 6371229.0
RHO0 = 1.2
HS = 8000.0


def exponential(h):
    return RHO0 * np.exp(-h / HS)


def constant(h):
    return RHO0


def reference(angle, H_max=86400.0, R=R_EARTH, RI=1.000276):
    """Documented integral for the exponential atmosphere, rho0 = rho(h=0).

    The substitution h = t**2 removes the 1/sqrt(h) singularity at the horizon.
    Evaluated with 600-point Gauss-Legendre quadrature.
    """
    x, w = np.polynomial.legendre.leggauss(600)
    t_max = np.sqrt(H_max)
    t = 0.5 * t_max * (x + 1.0)
    wt = 0.5 * t_max * w
    h = t**2
    rho = RHO0 * np.exp(-h / HS)
    bracket = 1.0 + 2.0 * (RI - 1.0) * (1.0 - rho / RHO0)
    ratio = np.cos(np.radians(angle)) / (1.0 + h / R)
    return float(np.sum(wt * 2.0 * t * rho / np.sqrt(1.0 - bracket * ratio**2)))


def test_vertical_exponential_is_column_mass():
    # cos(90 deg) = 0, so m = int_0^H rho dh = rho0*Hs*(1 - exp(-H/Hs))
    # = 1.2*8000*(1 - exp(-86400/8000)) = 9600*(1 - exp(-10.8)) = 9599.804
    expected = 9600.0 * (1.0 - np.exp(-10.8))
    assert airmass(exponential, 90.0) == pytest.approx(expected, rel=1e-7)


def test_vertical_constant_density_default_H_max():
    # 1.2 kg/m^3 * 86400 m = 103680 kg/m^2
    assert airmass(constant, 90.0) == pytest.approx(103680.0, rel=1e-8)


def test_vertical_custom_H_max():
    # 9600*(1 - exp(-16000/8000)) = 9600*(1 - exp(-2)) = 8300.78
    expected = 9600.0 * (1.0 - np.exp(-2.0))
    assert airmass(exponential, 90.0, H_max=16000.0) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("angle", [0.0, 1.0, 10.0, 30.0, 60.0])
def test_constant_density_closed_form(angle):
    # rho/rho0 = 1 removes the refraction term. With r = R + h:
    # m = rho0 * int r/sqrt(r^2 - (R cos g)^2) dr
    #   = rho0 * (sqrt((R+H)^2 - (R cos g)^2) - R sin g)
    #   = rho0 * (sqrt(H^2 + 2RH + (R sin g)^2) - R sin g)
    H = 86400.0
    s = R_EARTH * np.sin(np.radians(angle))
    # rationalized to avoid subtracting two nearly equal numbers
    expected = RHO0 * (H**2 + 2.0 * R_EARTH * H) / (np.sqrt(H**2 + 2.0 * R_EARTH * H + s**2) + s)
    assert airmass(constant, angle) == pytest.approx(expected, rel=1e-6)


def test_constant_density_horizon_small_planet():
    # g = 0, R = 1000 m, H = 500 m: m = 1.2*sqrt(500^2 + 2*1000*500)
    # = 1.2*sqrt(1250000) = 1341.6408
    expected = 1.2 * np.sqrt(1250000.0)
    result = airmass(constant, 0.0, H_max=500.0, R_planet=1000.0)
    assert result == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("angle", [0.0, 0.5, 5.0, 20.0, 45.0, 80.0])
def test_exponential_with_default_refraction(angle):
    # expected: documented integral evaluated independently, see reference()
    assert airmass(exponential, angle) == pytest.approx(reference(angle), rel=1e-6)


@pytest.mark.parametrize("RI", [1.0, 1.001])
def test_exponential_custom_refractive_index_at_low_angle(RI):
    # expected: documented integral with the given RI, see reference()
    result = airmass(exponential, 2.0, RI=RI)
    assert result == pytest.approx(reference(2.0, RI=RI), rel=1e-6)


def test_custom_planet_radius():
    # expected: documented integral with R = 3389500 m, see reference()
    result = airmass(exponential, 3.0, R_planet=3389500.0)
    assert result == pytest.approx(reference(3.0, R=3389500.0), rel=1e-6)


def test_flat_planet_limit_is_secant_law():
    # R -> infinity and RI = 1: m = column / sin(30 deg) = 2 * 9600*(1 - exp(-10.8))
    expected = 2.0 * 9600.0 * (1.0 - np.exp(-10.8))
    result = airmass(exponential, 30.0, R_planet=1e14, RI=1.0)
    assert result == pytest.approx(expected, rel=1e-6)


def test_linear_in_density_scale():
    # rho/rho0 is unchanged by scaling, so m(3*rho) = 3*m(rho)
    base = airmass(exponential, 4.0)
    scaled = airmass(lambda h: 3.0 * exponential(h), 4.0)
    assert scaled == pytest.approx(3.0 * base, rel=1e-7)


def test_airmass_increases_toward_horizon():
    values = [airmass(exponential, a) for a in (90.0, 60.0, 30.0, 10.0, 3.0, 0.0)]
    assert np.all(np.diff(values) > 0)

# NOT SETTLED: The equation depends on cos^2, so an angle of -g returns the same mass as +g and ignores the ground or the dip below the observer; should negative angles raise an error or follow a tangent-path calculation instead?
# NOT SETTLED: The documentation does not say whether `angle` is the apparent (refracted) elevation or the true geometric one, which matters near the horizon; I would expect apparent elevation for this integral, so should callers with true solar elevation correct it first?
