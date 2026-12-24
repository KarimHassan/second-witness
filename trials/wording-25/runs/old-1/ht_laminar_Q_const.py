import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# The docstring states Nu = 4.354, but it also says the value is entirely
# theoretically derived and that other sources round it to 4.36.
# The theory (fully developed laminar pipe flow, uniform wall heat flux) gives:
#   u/u_m = 2*(1 - R**2), with R = r/r0
#   (1/R) d/dR(R dθ/dR) = u/u_m, so θ - θ_wall = R**2/2 - R**4/8 - 3/8
#   θ_bulk - θ_wall = integral_0^1 2*(u/u_m)*(θ - θ_wall)*R dR/2 = -11/48
#   dθ/dR at wall = 1 - 1/2 = 1/2
#   Nu = 2*(1/2)/(11/48) = 48/11 = 4.363636...
# These tests use the theoretical value, so a return of 4.354 will fail.


def test_returns_finite_float():
    Nu = laminar_Q_const()
    assert isinstance(Nu, float)
    assert np.isfinite(Nu)


def test_matches_analytical_solution():
    # 48/11 = 4.363636...; abs=5e-4 allows the three-decimal value 4.364
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=0, abs=5e-4)


def test_rounds_to_documented_two_decimal_value():
    # 48/11 = 4.363636... -> 4.36 to two decimals
    assert np.round(laminar_Q_const(), 2) == pytest.approx(4.36, rel=0, abs=1e-12)


def test_matches_numerical_energy_balance():
    # Gauss-Legendre quadrature on R in [0, 1], exact for these polynomials
    x, w = np.polynomial.legendre.leggauss(10)
    R = 0.5 * (x + 1.0)
    w = 0.5 * w
    velocity = 2.0 * (1.0 - R**2)  # u/u_m
    theta = R**2 / 2.0 - R**4 / 8.0 - 3.0 / 8.0  # θ - θ_wall
    theta_bulk = np.sum(w * velocity * theta * R) / np.sum(w * velocity * R)  # -11/48
    wall_gradient = 1.0 / 2.0  # dθ/dR at R = 1
    expected = 2.0 * wall_gradient / (0.0 - theta_bulk)  # 1/(11/48) = 48/11
    assert laminar_Q_const() == pytest.approx(expected, rel=0, abs=5e-4)


# LOOKS WRONG: the docstring states Nu = 4.354, I would expect 48/11 = 4.3636 (4.364), because that is the analytical solution for uniform heat flux; 4.354 is possibly a transcription error, so check it against the VDI Heat Atlas.
# LOOKS WRONG: the Notes say many sources round to 4.36, but 4.354 rounds to 4.35, so 4.36 cannot be a rounding of the stated value.
