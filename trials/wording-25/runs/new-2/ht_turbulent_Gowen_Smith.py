import numpy as np
import pytest

from ht.conv_internal import turbulent_Gowen_Smith


def documented_equation(Re, Pr, fd):
    u = np.sqrt(fd / 8.0)
    return Re * Pr * u / (4.5 + (0.155 * (Re * u) ** 0.54 + 1.0 / u) * np.sqrt(Pr))


def test_docstring_example():
    # sqrt(0.0185/8) = 0.04808846; Re*sqrt(f/8) = 4808.846
    # 0.155*4808.846**0.54 = 15.0881; sqrt(8/f) = 20.7950
    # denominator = 4.5 + 35.8831*sqrt(1.2) = 43.8080
    # Nu = 4808.846*1.2/43.8080 = 131.725
    result = turbulent_Gowen_Smith(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(131.72530453824106, rel=1e-10)


def test_low_Re_low_Pr():
    # sqrt(0.032/8) = 0.0632455532; Re*sqrt(f/8) = 632.455532
    # 0.155*632.455532**0.54 = 0.155*32.550390 = 5.045310
    # sqrt(8/f) = 15.811388
    # denominator = 4.5 + 20.856698*sqrt(0.7) = 21.949966
    # Nu = 632.455532*0.7/21.949966 = 20.169456
    result = turbulent_Gowen_Smith(Re=1e4, Pr=0.7, fd=0.032)
    assert result == pytest.approx(20.169456, rel=1e-5)


def test_unit_Pr():
    # sqrt(0.02/8) = 0.05; Re*sqrt(f/8) = 1000
    # 0.155*1000**0.54 = 0.155*41.686938 = 6.461475
    # denominator = 4.5 + (6.461475 + 20)*1 = 30.961475
    # Nu = 1000*1/30.961475 = 32.298203
    result = turbulent_Gowen_Smith(Re=2e4, Pr=1.0, fd=0.02)
    assert result == pytest.approx(32.298203, rel=1e-6)


def test_upper_Re():
    # sqrt(0.08/8) = 0.1; Re*sqrt(f/8) = 5000
    # 0.155*5000**0.54 = 0.155*99.413142 = 15.409037
    # denominator = 4.5 + (15.409037 + 10)*sqrt(4) = 55.318074
    # Nu = 5000*4/55.318074 = 361.54549
    result = turbulent_Gowen_Smith(Re=5e4, Pr=4.0, fd=0.08)
    assert result == pytest.approx(361.54549, rel=1e-6)


@pytest.mark.parametrize("Re", [1e4, 2.5e4, 5e4])
@pytest.mark.parametrize("Pr", [0.7, 3.0, 14.3])
@pytest.mark.parametrize("fd", [0.02, 0.05, 0.1])
def test_matches_documented_equation_over_range(Re, Pr, fd):
    # Expected: Re*Pr*sqrt(fd/8) / (4.5 + (0.155*(Re*sqrt(fd/8))**0.54 + sqrt(8/fd))*sqrt(Pr))
    result = turbulent_Gowen_Smith(Re=Re, Pr=Pr, fd=fd)
    assert result == pytest.approx(documented_equation(Re, Pr, fd), rel=1e-12)


# LOOKS WRONG: the roughness term is 0.155*(Re*(f/8)^0.5)^0.54 and there is no eD input, but I would expect the roughness Reynolds number (eD*Re*(f/8)^0.5)^0.54, since the source covers rough surfaces and the Notes give an eD range.
# LOOKS WRONG: the example uses Re=1E5, but the Notes limit Re to 10^4 through 5E4, so the example should use a Reynolds number inside that range.
# WORDING: "turbulent flows in pipe", should be "turbulent flows in a pipe".
