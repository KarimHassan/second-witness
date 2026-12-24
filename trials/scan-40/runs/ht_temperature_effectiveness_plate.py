import numpy as np
import pytest

from ht.hx import temperature_effectiveness_plate as plate


def Pp(x, y):
    return (1 - np.exp(-x*(1 + y)))/(1 + y)


def Pc(x, y):
    if np.isclose(y, 1.0, rtol=0, atol=1e-12):
        return x/(1 + x)  # continuous limit of P_c as y -> 1
    return (1 - np.exp(-x*(1 - y)))/(1 - y*np.exp(-x*(1 - y)))


def close(value):
    return pytest.approx(value, rel=1e-9)


FLAGS = [(True, True), (True, False), (False, True), (False, False)]


@pytest.mark.parametrize("passes", [True, False])
def test_1_1_parallel(passes):
    # Pp(2, 0.5) = (1 - e^-3)/1.5 = 0.950213/1.5 = 0.633475
    result = plate(0.5, 2.0, 1, 1, counterflow=False, passes_counterflow=passes)
    assert result == close(Pp(2.0, 0.5))


@pytest.mark.parametrize("passes", [True, False])
def test_1_1_counterflow(passes):
    # Pc(2, 0.5) = (1 - e^-1)/(1 - 0.5e^-1) = 0.632121/0.816060 = 0.774600
    result = plate(0.5, 2.0, 1, 1, counterflow=True, passes_counterflow=passes)
    assert result == close(Pc(2.0, 0.5))


def test_1_1_counterflow_balanced_limit():
    # R1 = 1: Pc -> NTU/(1 + NTU) = 2/3
    assert plate(1.0, 2.0, 1, 1) == close(2.0/3.0)


@pytest.mark.parametrize("counterflow, passes", FLAGS)
def test_1_2(counterflow, passes):
    # A = Pp(2, 0.25) = 0.734332; B = Pc(2, 0.25) = 0.822766
    # 0.5*(A + B - 0.5*A*B*0.5) = 0.5*(1.557098 - 0.151046) = 0.703026
    A, B = Pp(2.0, 0.25), Pc(2.0, 0.25)
    result = plate(0.5, 2.0, 1, 2, counterflow=counterflow, passes_counterflow=passes)
    assert result == close(0.5*(A + B - 0.5*A*B*0.5))


@pytest.mark.parametrize("counterflow, passes", FLAGS)
def test_2_1(counterflow, passes):
    # side 2 is the single pass: R2 = 1/2, NTU2 = 1*2 = 2, P2 = 0.703026 (1-2 case)
    # P1 = P2/R1 = 0.703026/2 = 0.351513
    A, B = Pp(2.0, 0.25), Pc(2.0, 0.25)
    result = plate(2.0, 1.0, 2, 1, counterflow=counterflow, passes_counterflow=passes)
    assert result == close(0.5*(A + B - 0.25*A*B)/2.0)


def test_1_2_pc_balanced_limit():
    # R1 = 2, so y = 1: A = Pp(1, 1) = (1 - e^-2)/2 = 0.432332; B = 1/2
    # 0.5*(A + B - 0.5*A*B*2) = 0.5*(0.932332 - 0.216166) = 0.358083
    A, B = Pp(1.0, 1.0), 0.5
    assert plate(2.0, 1.0, 1, 2) == close(0.5*(A + B - A*B))


def test_1_3_default_end_passes_counterflow():
    # A = Pp(2, 1/6) = 0.774024; B = Pc(2, 1/6) = 0.837487
    # (A + B*(1 - 0.5A/3)*(2 - 0.5B/3))/3 = (0.774024 + 1.357079)/3 = 0.710368
    A, B = Pp(2.0, 0.5/3), Pc(2.0, 0.5/3)
    expected = (A + B*(1 - 0.5*A/3)*(2 - 0.5*B/3))/3
    assert plate(0.5, 2.0, 1, 3) == close(expected)


def test_3_1_default_end_passes_counterflow():
    # R2 = 1/2, NTU2 = 2, P2 = 0.710368 (1-3 case); P1 = P2/2 = 0.355184
    A, B = Pp(2.0, 0.5/3), Pc(2.0, 0.5/3)
    expected = (A + B*(1 - 0.5*A/3)*(2 - 0.5*B/3))/3/2.0
    assert plate(2.0, 1.0, 3, 1) == close(expected)


def test_documented_example_3_1():
    # R2 = 3, NTU2 = 1/3: A = Pp(1/3, 1) = 0.243291; B = Pc(1/3, 1) = 0.25
    # P2 = (A + B*(1 - A)*(2 - B))/3 = 0.191450; P1 = 3*P2 = 0.574351
    assert plate(1/3., 1.0, 3, 1) == pytest.approx(0.5743514352720835, rel=1e-9)


def test_documented_example_1_3():
    # A = Pp(1, 1/9), B = Pc(1, 1/9)
    # (A + B*(1 - A/9)*(2 - B/9))/3 = 0.571873
    A, B = Pp(1.0, 1/9.), Pc(1.0, 1/9.)
    expected = (A + B*(1 - A/9)*(2 - B/9))/3
    assert expected == pytest.approx(0.5718726757657066, rel=1e-9)
    assert plate(1/3., 1.0, 1, 3) == close(expected)


@pytest.mark.parametrize("counterflow, passes", FLAGS)
def test_1_4(counterflow, passes):
    # A = Pp(2, 0.125) = 0.795201; B = Pc(2, 0.125) = 0.844572
    # Q = (1 - A/8)^2 (1 - B/8)^2 = 0.648867; P1 = (1 - Q)/0.5 = 0.702266
    A, B = Pp(2.0, 0.125), Pc(2.0, 0.125)
    Q = (1 - A*0.5/4)**2*(1 - B*0.5/4)**2
    result = plate(0.5, 2.0, 1, 4, counterflow=counterflow, passes_counterflow=passes)
    assert result == close((1 - Q)/0.5)


@pytest.mark.parametrize("counterflow, passes", FLAGS)
def test_4_1(counterflow, passes):
    # R2 = 1/2, NTU2 = 2, P2 = 0.702266 (1-4 case); P1 = P2/2 = 0.351133
    A, B = Pp(2.0, 0.125), Pc(2.0, 0.125)
    Q = (1 - A/8)**2*(1 - B/8)**2
    result = plate(2.0, 1.0, 4, 1, counterflow=counterflow, passes_counterflow=passes)
    assert result == close((1 - Q)/0.5/2.0)


def test_2_2_parallel_passes_parallel():
    # Pp(2, 0.5) = 0.633475
    result = plate(0.5, 2.0, 2, 2, counterflow=False, passes_counterflow=False)
    assert result == close(Pp(2.0, 0.5))


def test_2_2_parallel_passes_counterflow():
    # B = Pc(1, 0.5) = 0.564733; B*(2 - 1.5B) = 0.651081
    B = Pc(1.0, 0.5)
    result = plate(0.5, 2.0, 2, 2, counterflow=False, passes_counterflow=True)
    assert result == close(B*(2 - B*1.5))


def test_2_2_counterflow_passes_parallel():
    # A = Pp(1, 0.5) = 0.517913
    # (2A - 1.5A^2)/(1 - 0.5A^2) = 0.633475/0.865883 = 0.731594
    A = Pp(1.0, 0.5)
    result = plate(0.5, 2.0, 2, 2, counterflow=True, passes_counterflow=False)
    assert result == close((2*A - A**2*1.5)/(1 - 0.5*A**2))


def test_2_2_counterflow_passes_counterflow():
    # Pc(2, 0.5) = 0.774600
    result = plate(0.5, 2.0, 2, 2, counterflow=True, passes_counterflow=True)
    assert result == close(Pc(2.0, 0.5))


def expected_2_3_parallel():
    # D = 2*0.5/3 = 1/3; A = Pp(1, 1/3) = 0.552302; B = Pc(1, 1/3) = 0.587050
    # 1.139352 - 0.216555 - 0.324229 + 0.054727 - 0.001298 = 0.651997
    D = 1/3.
    A, B = Pp(1.0, D), Pc(1.0, D)
    return (A + B - (2/9. + D/3)*(A**2 + B**2) - (5/9. + 4*D/3)*A*B
            + D*(1 + D)*A*B*(A + B)/3 - D**2*A**2*B**2/9)


def expected_2_3_counter():
    # G = Pc(1, 1/3) = 0.587050; H = Pp(1, 1/3) = 0.552302
    # E = 3/G = 5.1103; F = 3/H = 5.4318
    # A = 71.19/669.9 = 0.1063; B = 0.0804; C = 0.1749; D = 0.1410
    # P1 = (A + 0.5B + 0.5C + D)/0.5 = 0.750
    R = 0.5
    G, H = Pc(1.0, 2*R/3), Pp(1.0, 2*R/3)
    E, F = 3/(2*R*G), 3/(2*R*H)
    A = ((2*R*E*F**2 - 2*E*F + F - F**2)
         / (2*R*E**2*F**2 - E**2 - F**2 - 2*E*F + E + F))
    B = A*(E - 1)/F
    C = (1 - A)/E
    D = R*E**2*C - R*E + R - C/2
    return (A + 0.5*B + 0.5*C + D)/R


def test_2_3_parallel():
    assert plate(0.5, 2.0, 2, 3, counterflow=False) == close(expected_2_3_parallel())


def test_2_3_counterflow():
    assert plate(0.5, 2.0, 2, 3, counterflow=True) == close(expected_2_3_counter())


def test_3_2_parallel():
    # R2 = 1/2, NTU2 = 2; P1 = P2/2 = 0.651997/2 = 0.325999
    assert plate(2.0, 1.0, 3, 2, counterflow=False) == close(expected_2_3_parallel()/2)


def test_3_2_counterflow():
    # R2 = 1/2, NTU2 = 2; P1 = P2/2 = 0.750/2 = 0.375
    assert plate(2.0, 1.0, 3, 2, counterflow=True) == close(expected_2_3_counter()/2)


def D_2_4():
    # A = Pp(1, 0.25) = 0.570796; B = Pc(1, 0.25) = 0.598286
    # D = (A + B - 0.25AB)/2 = 0.541854
    A, B = Pp(1.0, 0.25), Pc(1.0, 0.25)
    return (A + B - 0.5*A*B*0.5)/2


def test_2_4_parallel():
    # 2D - 1.5D^2 = 0.643300
    D = D_2_4()
    assert plate(0.5, 2.0, 2, 4, counterflow=False) == close(2*D - 1.5*D**2)


def test_2_4_counterflow():
    # (2D - 1.5D^2)/(1 - 0.5D^2) = 0.643300/0.853197 = 0.753988
    D = D_2_4()
    expected = (2*D - 1.5*D**2)/(1 - 0.5*D**2)
    assert plate(0.5, 2.0, 2, 4, counterflow=True) == close(expected)


def test_4_2_parallel():
    # P1 = P2/2 = 0.643300/2 = 0.321650
    D = D_2_4()
    assert plate(2.0, 1.0, 4, 2, counterflow=False) == close((2*D - 1.5*D**2)/2)


def test_4_2_counterflow():
    # P1 = P2/2 = 0.753988/2 = 0.376994
    D = D_2_4()
    expected = (2*D - 1.5*D**2)/(1 - 0.5*D**2)/2
    assert plate(2.0, 1.0, 4, 2, counterflow=True) == close(expected)


@pytest.mark.parametrize("Np1, Np2", [(3, 3), (4, 4), (1, 5), (5, 1), (3, 4)])
def test_unsupported_pass_numbers_raise(Np1, Np2):
    with pytest.raises(Exception):
        plate(0.5, 2.0, Np1, Np2)

# NOT SETTLED: For 1-3 and 3-1, the documentation does not say whether `counterflow` or `passes_counterflow` selects the end-pass orientation (only the default is tested); which flag gives the parallel-end-pass formula?
# NOT SETTLED: R1 = 0 (for example, an isothermal other stream) divides by zero in the documented 1-4 and counterflow 2-3 equations and in the side-swapping conversion; should the function return the limit 1 - exp(-NTU1) or raise?
# NOT SETTLED: For 2-3, 3-2, 2-4 and 4-2, the documentation gives no dependence on `passes_counterflow` (only the default is tested); is `passes_counterflow=False` ignored, rejected, or a different result?
