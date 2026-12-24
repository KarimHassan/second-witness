import numpy as np
import pytest
from numpy.polynomial import Polynomial

from ht.conv_internal import laminar_Q_const

# NOTE: the documented constant (4.354) and the theory the documentation invokes
# (48/11 = 4.363636...) disagree. Both are tested, so no single return value can
# pass the whole file. A pass on the documented value alone only shows that the
# code matches its docstring, not that the number is physically correct.


def test_returns_float():
    assert isinstance(laminar_Q_const(), float)


def test_matches_documented_value():
    # Docstring equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=0, abs=1e-12)


def test_matches_analytical_solution():
    # Fully developed laminar pipe flow, uniform wall heat flux:
    # Nu = 48/11 = 4.363636...
    # abs=5e-4 accepts the three-decimal rounding 4.364.
    assert laminar_Q_const() == pytest.approx(48.0 / 11.0, rel=0, abs=5e-4)


def test_matches_energy_equation_solution():
    # Solve the energy equation with radius R = 1 and r as the variable.
    r = Polynomial([0.0, 1.0])
    # Parabolic velocity profile: u/u_mean = 2*(1 - r^2)
    u = 2.0 * (1.0 - r**2)
    # (1/r) d/dr(r dT/dr) = u  =>  r dT/dr = integral(u*r) = r^2 - r^4/2
    flux = (u * r).integ(lbnd=0)
    # Dividing by r: dT/dr = r - r^3/2  =>  T = r^2/2 - r^4/8, with T(0) = 0
    dTdr = Polynomial(flux.coef[1:])
    T = dTdr.integ(lbnd=0)
    # Bulk temperature: integral(u*T*r) / integral(u*r) = 7/48
    T_bulk = (u * T * r).integ(lbnd=0)(1.0) / flux(1.0)
    # Nu = D * dT/dr|wall / (T_wall - T_bulk)
    #    = 2 * (1/2) / (3/8 - 7/48) = 48/11
    Nu = 2.0 * dTdr(1.0) / (T(1.0) - T_bulk)

    np.testing.assert_allclose(Nu, 48.0 / 11.0, rtol=1e-12)
    assert laminar_Q_const() == pytest.approx(Nu, rel=0, abs=5e-4)


# LOOKS WRONG: Nu = 4.354 is stated, I would expect 48/11 = 4.3636 (4.364), because that is the analytical result for uniform heat flux; 4.354 looks like a one-digit typo.
# LOOKS WRONG: "Many sources round to 4.36, but [3] does not" is used to support 4.354, I would expect [3] (VDI Heat Atlas) to give 4.364, because 4.354 does not round to 4.36 and is not a more precise form of it.
