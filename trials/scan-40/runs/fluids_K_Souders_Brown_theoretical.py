import numpy as np
import pytest

from fluids.separator import K_Souders_Brown_theoretical


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=0.0)


def test_documented_example():
    # sqrt(4*9.80665*150e-6/(3*0.5)) = sqrt(0.00392266) = 0.0626311424...
    result = K_Souders_Brown_theoretical(D=150e-6, Cd=0.5)
    assert result == approx(0.06263114241333939)


def test_millimetre_droplet_default_gravity():
    # 4*9.80665*1e-3 = 0.0392266; 3*0.44 = 1.32
    expected = np.sqrt(0.0392266 / 1.32)
    assert K_Souders_Brown_theoretical(D=1e-3, Cd=0.44) == approx(expected)


def test_high_drag_coefficient():
    # 4*9.80665*1e-5 = 0.000392266; 3*24 = 72
    expected = np.sqrt(0.000392266 / 72.0)
    assert K_Souders_Brown_theoretical(D=1e-5, Cd=24.0) == approx(expected)


def test_unit_result_with_custom_gravity():
    # sqrt(4*1*0.75/(3*1)) = sqrt(1) = 1
    assert K_Souders_Brown_theoretical(D=0.75, Cd=1.0, g=1.0) == approx(1.0)


def test_exact_square_with_custom_gravity():
    # sqrt(4*4*3/(3*1)) = sqrt(16) = 4
    assert K_Souders_Brown_theoretical(D=3.0, Cd=1.0, g=4.0) == approx(4.0)


def test_lunar_gravity():
    # 4*1.62*1e-4 = 6.48e-4; 6.48e-4/(3*2) = 1.08e-4
    result = K_Souders_Brown_theoretical(D=1e-4, Cd=2.0, g=1.62)
    assert result == approx(np.sqrt(1.08e-4))


def test_positional_arguments_order():
    # D=0.3, Cd=0.1, g=10: 4*10*0.3/(3*0.1) = 12/0.3 = 40
    assert K_Souders_Brown_theoretical(0.3, 0.1, 10.0) == approx(np.sqrt(40.0))


def test_default_gravity_is_standard_gravity():
    # standard gravity is 9.80665 m/s^2, consistent with the documented example
    default = K_Souders_Brown_theoretical(D=2e-4, Cd=0.8)
    explicit = K_Souders_Brown_theoretical(D=2e-4, Cd=0.8, g=9.80665)
    assert default == approx(explicit)


def test_zero_gravity_gives_zero():
    # sqrt(4*0*1e-4/(3*0.5)) = 0
    assert K_Souders_Brown_theoretical(D=1e-4, Cd=0.5, g=0.0) == 0.0


@pytest.mark.parametrize("D", [1e-6, 1e-4, 1e-2])
@pytest.mark.parametrize("Cd", [0.1, 0.44, 10.0, 1000.0])
def test_equation_over_range(D, Cd):
    # K^2 = 4*g*D/(3*Cd), with g = 9.80665
    K = K_Souders_Brown_theoretical(D=D, Cd=Cd)
    assert K**2 == approx(4.0 * 9.80665 * D / (3.0 * Cd))


def test_quadrupling_diameter_doubles_K():
    # K is proportional to sqrt(D): sqrt(4) = 2
    small = K_Souders_Brown_theoretical(D=1e-4, Cd=0.5)
    large = K_Souders_Brown_theoretical(D=4e-4, Cd=0.5)
    assert large == approx(2.0 * small)


def test_quadrupling_drag_coefficient_halves_K():
    # K is proportional to 1/sqrt(Cd): 1/sqrt(4) = 0.5
    low = K_Souders_Brown_theoretical(D=1e-4, Cd=0.5)
    high = K_Souders_Brown_theoretical(D=1e-4, Cd=2.0)
    assert high == approx(0.5 * low)


def test_terminal_velocity_satisfies_force_balance():
    D, Cd, rhol, rhog = 150e-6, 1.2, 700.0, 1.3
    # Souders-Brown velocity: V = K*sqrt((rhol - rhog)/rhog)
    V = K_Souders_Brown_theoretical(D=D, Cd=Cd) * np.sqrt((rhol - rhog) / rhog)
    # drag = 0.5*Cd*rhog*V^2 * pi*D^2/4
    drag = 0.5 * Cd * rhog * V**2 * np.pi * D**2 / 4.0
    # net weight = pi*D^3/6 * (rhol - rhog) * g
    weight = np.pi * D**3 / 6.0 * (rhol - rhog) * 9.80665
    assert drag == approx(weight)
