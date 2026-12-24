import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# API 520 Part 1, SI form: W in kg/h, P in kPa absolute, A in mm^2.
#   C  = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k)) / (1 - r)),  r = P2/P1
#   Flow is critical when P2/P1 <= (2/(k+1))**(k/(k-1))
# The function takes kg/s and Pa and returns m^2.


def expected_critical(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    C = 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))
    A_mm2 = m * 3600.0 / (C * Kd * (P1 / 1000.0) * Kb * Kc) * np.sqrt(T * Z / MW)
    return A_mm2 * 1e-6


def expected_subcritical(m, T, Z, MW, k, P1, P2=101325.0, Kd=0.975, Kc=1.0):
    r = P2 / P1
    F2 = np.sqrt(k / (k - 1.0) * r ** (2.0 / k)
                 * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))
    A_mm2 = (17.9 * m * 3600.0 / (F2 * Kd * Kc)
             * np.sqrt(T * Z / (MW * (P1 / 1000.0) * ((P1 - P2) / 1000.0))))
    return A_mm2 * 1e-6


EXAMPLE = dict(m=24270 / 3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)
AIR = dict(m=1.0, T=300.0, Z=1.0, MW=28.97, k=1.4)


def test_critical_documented_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.0248901
    # sqrt(348*0.9/51) = 2.478140
    # A = 24270*2.478140/(0.0248901*0.975*670) = 3699.04 mm^2
    assert API520_A_g(**EXAMPLE) == pytest.approx(3699.04e-6, rel=1e-4)


def test_subcritical_documented_example():
    # r = 532/670 = 0.794030, F2 = 0.854774
    # sqrt(348*0.9/(51*670*138)) = 0.00814984
    # A = 17.9*24270*0.00814984/(0.854774*0.975) = 4248.31 mm^2
    assert API520_A_g(P2=532e3, **EXAMPLE) == pytest.approx(4248.31e-6, rel=1e-4)


def test_critical_air_hand_value():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.0270332
    # sqrt(300*1/28.97) = 3.218002
    # A = 3600*3.218002/(0.0270332*0.975*1000) = 439.528 mm^2
    assert API520_A_g(P1=1e6, **AIR) == pytest.approx(439.528e-6, rel=1e-4)


def test_subcritical_air_default_backpressure_hand_value():
    # r = 101325/150000 = 0.6755 > 0.5283, so subcritical; F2 = 0.808074
    # sqrt(300/(28.97*150*48.675)) = 0.0376606
    # A = 17.9*3600*0.0376606/(0.808074*0.975) = 3080.26 mm^2
    assert API520_A_g(P1=150e3, **AIR) == pytest.approx(3080.26e-6, rel=1e-4)


@pytest.mark.parametrize("k", [1.01, 1.11, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("P1", [500e3, 2e6, 20e6])
def test_critical_matches_equation_over_range(k, P1):
    args = dict(m=2.5, T=400.0, Z=0.85, MW=44.0, k=k, P1=P1)
    # A = W/(C*Kd*P1*Kb*Kc)*sqrt(T*Z/M), default P2 gives r < critical ratio
    assert API520_A_g(**args) == pytest.approx(expected_critical(**args), rel=1e-6)


@pytest.mark.parametrize("k", [1.11, 1.4, 1.67])
@pytest.mark.parametrize("r", [0.7, 0.8, 0.9, 0.98])
def test_subcritical_matches_equation_over_range(k, r):
    args = dict(m=2.5, T=400.0, Z=0.85, MW=44.0, k=k, P1=800e3, P2=r * 800e3)
    # A = 17.9*W/(F2*Kd*Kc)*sqrt(T*Z/(M*P1*(P1-P2))), r > critical ratio
    assert API520_A_g(**args) == pytest.approx(expected_subcritical(**args), rel=1e-6)


def test_critical_area_independent_of_backpressure():
    # P2 does not appear in the critical equation; r = 0.1 and 0.4 are critical
    low = API520_A_g(P1=1e6, P2=100e3, **AIR)
    high = API520_A_g(P1=1e6, P2=400e3, **AIR)
    assert low == pytest.approx(high, rel=1e-12)


def test_critical_correction_factors_divide_area():
    # A = 3699.04e-6*0.975/(0.62*0.8*0.9) m^2
    expected = expected_critical(Kd=0.62, Kb=0.8, Kc=0.9, **EXAMPLE)
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **EXAMPLE)
    assert result == pytest.approx(expected, rel=1e-6)


def test_subcritical_Kd_and_Kc_divide_area():
    # A = 4248.31e-6*0.975/(0.62*0.9) = 7423.6e-6 m^2
    result = API520_A_g(P2=532e3, Kd=0.62, Kc=0.9, **EXAMPLE)
    assert result == pytest.approx(4248.31e-6 * 0.975 / (0.62 * 0.9), rel=1e-4)


def test_subcritical_equation_has_no_Kb():
    # Kb is absent from the documented subcritical equation: A stays 4248.31 mm^2
    result = API520_A_g(P2=532e3, Kb=0.8, **EXAMPLE)
    assert result == pytest.approx(4248.31e-6, rel=1e-4)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    # A is linear in W in both equations, so doubling m doubles A
    args = dict(EXAMPLE, P2=P2)
    base = API520_A_g(**args)
    args["m"] *= 2.0
    assert API520_A_g(**args) == pytest.approx(2.0 * base, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt(T*Z/M): 4*T and M unchanged gives 2*A
    args = dict(EXAMPLE, P2=P2)
    base = API520_A_g(**args)
    args["T"] *= 4.0
    assert API520_A_g(**args) == pytest.approx(2.0 * base, rel=1e-12)


# LOOKS WRONG: Kd is 0.62 "when used with a rupture disc", I would expect 0.62 only when no relief valve is installed and the rupture disk alone is sized, because API 520 keeps 0.975 for a valve with a disk (which is covered by Kc).
# LOOKS WRONG: P2 is described as the "built-up backpressure", I would expect total absolute backpressure (superimposed plus built-up), because P2/P1 and P1-P2 need the full outlet pressure and the default is atmospheric.
