import numpy as np
import pytest
from numpy.polynomial import Polynomial

from ht.conv_internal import laminar_Q_const


def test_returns_finite_float():
    Nu = laminar_Q_const()
    assert isinstance(Nu, float)
    assert np.isfinite(Nu)


def test_matches_documented_constant():
    # Documented equation: Nu = 4.354.
    # This conflicts with the theoretical value 48/11 tested below.
    # Passing this test only shows agreement with the docstring.
    assert laminar_Q_const() == pytest.approx(4.354, rel=0, abs=1e-12)


def test_matches_theoretical_derivation():
    # Circular tube of radius 1, k = 1, wall heat flux q = 1,
    # fully developed velocity u/um = 2*(1 - r^2).
    # Energy balance: (1/r) d/dr(r dT/dr) = 2*u/um
    r = Polynomial([0, 1])
    u = 2 * (1 - r**2)
    r_dTdr = (2 * u * r).integ()            # 2r^2 - r^4
    dTdr = Polynomial(r_dTdr.coef[1:])      # 2r - r^3, so dT/dr = 1 at the wall
    T = dTdr.integ()                        # r^2 - r^4/4
    T_wall = T(1.0)                         # 3/4
    T_bulk = (u * T * r).integ()(1.0) / (u * r).integ()(1.0)  # 7/24
    Nu_theory = 1.0 * 2.0 / (T_wall - T_bulk)  # 2/(11/24) = 48/11 = 4.363636...

    assert Nu_theory == pytest.approx(48 / 11, rel=1e-12)
    # abs=5e-4 allows a value rounded to three decimals, such as 4.364
    assert laminar_Q_const() == pytest.approx(Nu_theory, rel=0, abs=5e-4)


def test_rounds_to_value_quoted_in_notes():
    # Notes: "Many sources round to 4.36"; 48/11 = 4.3636... -> 4.36
    assert round(laminar_Q_const(), 2) == 4.36


# LOOKS WRONG: Nu = 4.354 is stated, but 48/11 = 4.3636 (about 4.364) is expected, because that is the exact solution for fully developed laminar flow in a circular tube with constant heat flux.
# LOOKS WRONG: The notes say other sources round this value to 4.36, but 4.354 rounds to 4.35, so the two statements contradict each other.
# LOOKS WRONG: The notes say VDI [3] does not round to 4.36, apparently offering it as support for 4.354, but I recall VDI giving 4.364; check the cited page.

# WORDING: "fully thermally and hydraulically developed and flows" should be "fully thermally and hydraulically developed flows".
