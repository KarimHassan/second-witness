import numpy as np
import pytest

from fluids.compressible import Panhandle_B

# Documented equation:
#   Q = 152.88116*E*(Ts/Ps)^1.02 * [(P1^2 - P2^2)/(L*SG^0.961*Tavg*Zavg)]^0.51 * D^2.53
# Constant cross-check against Menon (1.002E-2; m^3/day, km, kPa, mm):
#   1.002E-2/86400 * 1000^1.02 * (1E-6*1E3)^0.51 * 1000^2.53
#   = 1.002E-2/86400 * 10^9.12 = 152.881..., which agrees with 152.88116
C = 152.88116
REL = 1e-6

# Base case, using the default Ts=288.7, Ps=101325, Zavg=1, E=0.92
SG, T, L, D, P1, P2 = 0.693, 277.15, 160e3, 0.340, 90e5, 20e5

# Q = 152.88116*0.92*(288.7/101325)^1.02
#     * [(90e5^2 - 20e5^2)/(160e3*0.693^0.961*277.15*1)]^0.51 * 0.340^2.53
# (about 42.35 m^3/s)
Q_BASE = (C*0.92*(288.7/101325.0)**1.02
          * ((90e5**2 - 20e5**2)/(160e3*0.693**0.961*277.15*1.0))**0.51
          * 0.340**2.53)


def test_flow_rate_defaults():
    result = Panhandle_B(SG=SG, Tavg=T, L=L, D=D, P1=P1, P2=P2)
    assert result == pytest.approx(Q_BASE, rel=REL)


def test_flow_rate_documented_example():
    # ln Q = ln(152.88116) + ln(0.92) + 1.02*ln(288.7/101325)
    #        + 0.51*ln(7.7e13/(160e3*0.693^0.961*277.15)) + 2.53*ln(0.340)
    #      = 5.02966 - 0.08338 - 5.97792 + 7.50708 - 2.72939 = 3.74605
    # Q = exp(3.74605) = 42.354
    result = Panhandle_B(D=0.340, P1=90e5, P2=20e5, L=160e3, SG=0.693, Tavg=277.15)
    assert result == pytest.approx(42.354, rel=1e-4)


def test_flow_rate_all_optional_parameters():
    # Q = 152.88116*0.85*(300/100000)^1.02
    #     * [(5e6^2 - 3e6^2)/(5e4*0.6^0.961*290*0.88)]^0.51 * 0.5^2.53
    expected = (C*0.85*(300.0/100000.0)**1.02
                * ((5e6**2 - 3e6**2)/(5e4*0.6**0.961*290.0*0.88))**0.51
                * 0.5**2.53)
    result = Panhandle_B(SG=0.6, Tavg=290.0, L=5e4, D=0.5, P1=5e6, P2=3e6,
                         Ts=300.0, Ps=100000.0, Zavg=0.88, E=0.85)
    assert result == pytest.approx(expected, rel=REL)


def test_solve_upstream_pressure():
    # X = [Q/(152.88116*E*(Ts/Ps)^1.02*D^2.53)]^(1/0.51)
    # P1 = sqrt(P2^2 + X*L*SG^0.961*Tavg*Zavg)
    Q = 30.0
    X = (Q/(C*0.92*(288.7/101325.0)**1.02*D**2.53))**(1.0/0.51)
    expected = np.sqrt(P2**2 + X*L*SG**0.961*T)
    result = Panhandle_B(SG=SG, Tavg=T, L=L, D=D, P2=P2, Q=Q)
    assert result == pytest.approx(expected, rel=REL)


def test_solve_downstream_pressure():
    # X = [Q/(152.88116*E*(Ts/Ps)^1.02*D^2.53)]^(1/0.51)
    # P2 = sqrt(P1^2 - X*L*SG^0.961*Tavg*Zavg)
    Q = 30.0
    X = (Q/(C*0.92*(288.7/101325.0)**1.02*D**2.53))**(1.0/0.51)
    expected = np.sqrt(P1**2 - X*L*SG**0.961*T)
    result = Panhandle_B(SG=SG, Tavg=T, L=L, D=D, P1=P1, Q=Q)
    assert result == pytest.approx(expected, rel=REL)


def test_solve_length():
    # X = [Q/(152.88116*E*(Ts/Ps)^1.02*D^2.53)]^(1/0.51)
    # L = (P1^2 - P2^2)/(X*SG^0.961*Tavg*Zavg)
    Q = 30.0
    X = (Q/(C*0.92*(288.7/101325.0)**1.02*D**2.53))**(1.0/0.51)
    expected = (P1**2 - P2**2)/(X*SG**0.961*T)
    result = Panhandle_B(SG=SG, Tavg=T, D=D, P1=P1, P2=P2, Q=Q)
    assert result == pytest.approx(expected, rel=REL)


def test_solve_diameter():
    # D = {Q/(152.88116*E*(Ts/Ps)^1.02
    #        *[(P1^2 - P2^2)/(L*SG^0.961*Tavg*Zavg)]^0.51)}^(1/2.53)
    Q = 30.0
    bracket = (P1**2 - P2**2)/(L*SG**0.961*T)
    expected = (Q/(C*0.92*(288.7/101325.0)**1.02*bracket**0.51))**(1.0/2.53)
    result = Panhandle_B(SG=SG, Tavg=T, L=L, P1=P1, P2=P2, Q=Q)
    assert result == pytest.approx(expected, rel=REL)


def test_solve_with_non_default_parameters():
    # L = (P1^2 - P2^2)/(X*SG^0.961*Tavg*Zavg), with
    # X = [12/(152.88116*0.8*(273.15/101000)^1.02*0.4^2.53)]^(1/0.51)
    X = (12.0/(C*0.8*(273.15/101000.0)**1.02*0.4**2.53))**(1.0/0.51)
    expected = (7e6**2 - 6e6**2)/(X*0.75**0.961*300.0*0.9)
    result = Panhandle_B(SG=0.75, Tavg=300.0, D=0.4, P1=7e6, P2=6e6, Q=12.0,
                         Ts=273.15, Ps=101000.0, Zavg=0.9, E=0.8)
    assert result == pytest.approx(expected, rel=REL)


def test_equal_pressures_give_zero_flow():
    # P1^2 - P2^2 = 0, so Q = 0
    result = Panhandle_B(SG=SG, Tavg=T, L=L, D=D, P1=P2, P2=P2)
    assert result == pytest.approx(0.0, abs=1e-12)
