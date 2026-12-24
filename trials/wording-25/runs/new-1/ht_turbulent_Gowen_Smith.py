import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def documented_equation(Re, Pr, fd):
    # Nu = Re*Pr*(f/8)^0.5 / {4.5 + [0.155*(Re*(f/8)^0.5)^0.54 + (8/f)^0.5]*Pr^0.5}
    root = np.sqrt(fd / 8.0)
    return Re * Pr * root / (
        4.5 + (0.155 * (Re * root) ** 0.54 + np.sqrt(8.0 / fd)) * np.sqrt(Pr)
    )


def test_hand_value_unit_prandtl():
    # f/8 = 0.0025, root = 0.05, (8/f)^0.5 = 20, Re*root = 1000
    # 1000^0.54 = 10^1.62 = 41.686938; times 0.155 = 6.461475
    # denominator = 4.5 + (6.461475 + 20)*1 = 30.961475
    # numerator = 2e4*1*0.05 = 1000
    # Nu = 1000/30.961475 = 32.298202
    assert turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02) == pytest.approx(32.298202, rel=1e-6)


def test_hand_value_prandtl_four():
    # f/8 = 0.01, root = 0.1, (8/f)^0.5 = 10, Re*root = 1000
    # 0.155*1000^0.54 = 6.461475
    # denominator = 4.5 + (6.461475 + 10)*2 = 37.422951
    # numerator = 1e4*4*0.1 = 4000
    # Nu = 4000/37.422951 = 106.88628
    assert turbulent_Gowen_Smith(Re=1e4, Pr=4.0, fd=0.08) == pytest.approx(106.88628, rel=1e-6)


def test_hand_value_upper_reynolds():
    # f/8 = 0.0025, root = 0.05, (8/f)^0.5 = 20, Re*root = 2500
    # 2500^0.54 = exp(0.54*7.824046) = exp(4.224985) = 68.37347
    # times 0.155 = 10.59789
    # denominator = 4.5 + (10.59789 + 20)*3 = 96.29366
    # numerator = 5e4*9*0.05 = 22500
    # Nu = 22500/96.29366 = 233.6602
    assert turbulent_Gowen_Smith(Re=5e4, Pr=9.0, fd=0.02) == pytest.approx(233.6602, rel=1e-5)


def test_docstring_example():
    # root = (0.0185/8)^0.5 = 0.0480885, Re*root = 4808.85
    # 0.155*4808.85^0.54 = 15.088; (8/f)^0.5 = 20.795
    # denominator = 4.5 + (15.088 + 20.795)*1.095445 = 43.808
    # numerator = 1e5*1.2*0.0480885 = 5770.6
    # Nu = 5770.6/43.808 = 131.725
    assert turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185) == pytest.approx(131.72530453824106, rel=1e-10)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 1.0, 5.0, 14.3])
@pytest.mark.parametrize("fd", [0.018, 0.04, 0.1])
def test_matches_documented_equation_over_range(Re, Pr, fd):
    # expected value is the documented equation evaluated term by term
    expected = documented_equation(Re, Pr, fd)
    assert turbulent_Gowen_Smith(Re, Pr, fd) == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: the equation and signature have no relative roughness although the Notes limit eD and the source covers rough surfaces, I would expect eD as an input, likely in a roughness Reynolds number eD*Re*(f/8)^0.5 raised to 0.54, so check the equation against the paper.
# LOOKS WRONG: the example gives Nu = 131.7 at Re=1e5, Pr=1.2, fd=0.0185, but I would expect about 250 (Gnielinski about 255, Dittus-Boelter about 247 for a smooth pipe), and roughness should not lower it, which also casts doubt on the equation.
# LOOKS WRONG: the example uses Re=1E5, but the stated range is 10^4 to 5E4, so the example should lie inside the range or the range should be corrected.
# WORDING: "turbulent flows in pipe", should be "turbulent flows in a pipe".
