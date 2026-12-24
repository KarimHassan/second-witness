import numpy as np
import pytest
from numpy.polynomial import Polynomial

from ht.conv_internal import laminar_Q_const

# The documented constant, 4.354, disagrees with the theory the docstring invokes.
# For fully developed laminar pipe flow with constant wall heat flux,
# Nu = 48/11 = 4.363636...
# These tests use the theoretical value, so a return of 4.354 fails them.
EXPECTED_NU = 48.0 / 11.0

# Allows the three-decimal form 4.364 (error 0.00036), but not 4.354 (error 0.0096).
ABS_TOL = 5e-4


def test_returns_float():
    assert isinstance(laminar_Q_const(), float)


def test_matches_analytical_value():
    # 48 / 11 = 4.363636...
    assert laminar_Q_const() == pytest.approx(EXPECTED_NU, rel=0, abs=ABS_TOL)


def test_matches_energy_equation_solution():
    # Radius R = 1, conductivity k = 1, wall heat flux q = 1, wall temperature = 0.
    r = Polynomial([0.0, 1.0])
    velocity = 2.0 * (1.0 - r**2)  # u / u_mean, Hagen-Poiseuille profile

    # Energy equation: (1/r) d/dr(r dT/dr) = A * velocity
    # r dT/dr = A * integral(velocity * r) = A * (r^2 - r^4/2)
    flux_shape = (velocity * r).integ(lbnd=0)
    # dT/dr = 1 at r = 1, so A = 1 / (1/2) = 2
    A = 1.0 / flux_shape(1.0)
    # dT/dr = 2r - r^3
    gradient = Polynomial((A * flux_shape).coef[1:])
    # T = r^2 - r^4/4 - 3/4, which is zero at the wall
    temperature = gradient.integ(lbnd=1)

    # T_bulk = (-11/96) / (1/4) = -11/24
    T_bulk = (temperature * velocity * r).integ(lbnd=0)(1.0) / flux_shape(1.0)
    # Nu = q * D / (k * (T_wall - T_bulk)) = 2 / (11/24) = 48/11
    Nu = 2.0 / (0.0 - T_bulk)

    np.testing.assert_allclose(Nu, EXPECTED_NU, rtol=1e-12)
    assert laminar_Q_const() == pytest.approx(Nu, rel=0, abs=ABS_TOL)


def test_rounds_to_commonly_quoted_value():
    # 48 / 11 = 4.3636..., which rounds to 4.36 at two decimals
    assert round(laminar_Q_const(), 2) == 4.36


# LOOKS WRONG: the docstring states Nu = 4.354, but I expect 4.364 (48/11 = 4.363636...), because that is the analytical constant-heat-flux solution; 4.354 looks like a digit error.
# LOOKS WRONG: the note says others round to 4.36 but [3] does not, yet 4.354 rounds to 4.35; I expect [3] to be checked, as I recall the VDI Heat Atlas giving 4.364.

# WORDING: "developed and flows" should be "developed flows".
# WORDING: "Perry`s" uses a backtick and should be "Perry's".
