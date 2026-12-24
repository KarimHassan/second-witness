import numpy as np
import pytest

from fluids.friction import Shacham_1980

# The documented equation gives the Fanning factor f_f:
#   1/sqrt(f_f) = -4*log10(A)  ->  f_f = 1/(16*log10(A)**2)
# The function returns the Darcy factor f_d = 4*f_f:
#   f_d = 1/(4*log10(A)**2)
# where A = eD/3.7 - (5.02/Re)*log10(eD/3.7 + 14.5/Re)

REL = 1e-10


def test_docstring_case_hand_arithmetic():
    # eD/3.7 = 2.7027027e-5; 14.5/Re = 1.45e-4; sum = 1.7202703e-4
    # log10(sum) = -3.764403; times -5.02e-5 = 1.889730e-4
    # A = 2.160000e-4; log10(A) = -3.665546
    # f_d = 1/(4*13.43623) = 0.0186064
    assert Shacham_1980(1e5, 1e-4) == pytest.approx(0.01860641215097828, rel=REL)


@pytest.mark.parametrize(
    "Re, eD",
    [
        (4e3, 0.0),    # lower Re limit, smooth
        (4e3, 0.05),   # lower Re limit, very rough
        (1e4, 1e-3),
        (1e5, 1e-4),
        (1e6, 1e-2),
        (1e7, 1e-6),
        (4e8, 0.0),    # upper Re limit, smooth
        (4e8, 0.05),   # upper Re limit, very rough
    ],
)
def test_matches_documented_equation(Re, eD):
    # arithmetic: inner = eD/3.7 + 14.5/Re
    #             A = eD/3.7 - 5.02/Re*log10(inner)
    #             f_d = 4*f_f = 4/(-4*log10(A))**2
    inner = eD / 3.7 + 14.5 / Re
    A = eD / 3.7 - 5.02 / Re * np.log10(inner)
    expected = 4.0 / (-4.0 * np.log10(A)) ** 2
    assert Shacham_1980(Re, eD) == pytest.approx(expected, rel=REL)


def test_smooth_pipe_hand_value():
    # Re = 1e5, eD = 0: inner = 1.45e-4; log10 = -3.838632
    # A = 5.02e-5*3.838632 = 1.926993e-4; log10(A) = -3.715120
    # f_d = 1/(4*13.802117) = 0.0181132
    assert Shacham_1980(1e5, 0.0) == pytest.approx(0.0181132, rel=1e-5)


def test_returns_darcy_not_fanning():
    # Darcy value at Re=1e5, eD=1e-4 is 0.0186064; Fanning would be 0.0046516
    assert Shacham_1980(1e5, 1e-4) > 0.01


def test_increases_with_roughness():
    # A grows with eD over these values, so log10(A)**2 shrinks and f_d rises
    values = [Shacham_1980(1e5, eD) for eD in (0.0, 1e-5, 1e-4, 1e-3, 1e-2)]
    assert np.all(np.diff(values) > 0)


def test_decreases_with_reynolds_number():
    # A shrinks as Re rises, so log10(A)**2 grows and f_d falls
    values = [Shacham_1980(Re, 1e-4) for Re in (4e3, 1e4, 1e5, 1e6, 1e7, 4e8)]
    assert np.all(np.diff(values) < 0)

# NOT SETTLED: The stated range is 4E3 <= Re <= 4E8, but behaviour outside it is not given. Should a call such as Re=1000 extrapolate the equation, switch to a laminar formula, or raise?
