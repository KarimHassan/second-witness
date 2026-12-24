import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def documented_equation(Re, Pr, fd):
    s = np.sqrt(fd / 8.0)
    return Re * Pr * s / (4.5 + (0.155 * (Re * s) ** 0.54 + np.sqrt(8.0 / fd)) * np.sqrt(Pr))


def test_hand_calculation_unit_prandtl():
    # s = sqrt(0.02/8) = 0.05; Re*s = 1000; 1000^0.54 = 41.686938347
    # denominator = 4.5 + (0.155*41.686938347 + 20)*1 = 30.961475444
    # numerator = 2e4*1*0.05 = 1000
    # Nu = 1000/30.961475444 = 32.298202
    assert turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02) == pytest.approx(32.298202, rel=1e-6)


def test_hand_calculation_moderate_prandtl():
    # s = sqrt(0.08/8) = 0.1; Re*s = 1000; 1000^0.54 = 41.686938347
    # denominator = 4.5 + (0.155*41.686938347 + 10)*sqrt(4) = 37.422950888
    # numerator = 1e4*4*0.1 = 4000
    # Nu = 4000/37.422950888 = 106.886280
    assert turbulent_Gowen_Smith(Re=1e4, Pr=4.0, fd=0.08) == pytest.approx(106.886280, rel=1e-6)


def test_hand_calculation_high_prandtl():
    # s = sqrt(0.0288/8) = 0.06; Re*s = 3000; 3000^0.54 = 75.447608
    # denominator = 4.5 + (0.155*75.447608 + 16.666667)*sqrt(9) = 89.583138
    # numerator = 5e4*9*0.06 = 27000
    # Nu = 27000/89.583138 = 301.39601
    assert turbulent_Gowen_Smith(Re=5e4, Pr=9.0, fd=0.0288) == pytest.approx(301.39601, rel=1e-6)


def test_documented_example():
    # s = sqrt(0.0185/8) = 0.0480885; Re*s = 4808.85; (Re*s)^0.54 = 97.342
    # denominator = 4.5 + (0.155*97.342 + 20.795)*sqrt(1.2) = 43.809
    # Nu = 1e5*1.2*0.0480885/43.809 = 131.725
    assert turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185) == pytest.approx(131.72530453824106, rel=1e-12)


@pytest.mark.parametrize("Re", [1.2e4, 2.5e4, 4.8e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.018, 0.04, 0.09])
def test_matches_documented_equation_over_range(Re, Pr, fd):
    # expected = Re*Pr*sqrt(fd/8) / (4.5 + [0.155*(Re*sqrt(fd/8))^0.54 + sqrt(8/fd)]*sqrt(Pr))
    expected = documented_equation(Re, Pr, fd)
    assert turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd) == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the Notes limit the method to 10^4 ≤ Re ≤ 5E4 but the example uses Re=1E5, I would expect an example inside the range, because this one is an extrapolation even though its value agrees with the equation.
