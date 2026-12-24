import numpy as np
import pytest

from fluids.fittings import K_to_Kv


@pytest.mark.parametrize(
    "K, D, expected",
    [
        (1.0, 1.0, 40000.0),  # 4e4*sqrt(1**4/1) = 4e4
        (4.0, 0.1, 200.0),  # 4e4*0.1**2/sqrt(4) = 400/2
        (0.25, 0.05, 200.0),  # 4e4*0.05**2/sqrt(0.25) = 100/0.5
        (100.0, 0.5, 1000.0),  # 4e4*0.5**2/sqrt(100) = 10000/10
        (16.0, 0.002, 0.04),  # 4e4*0.002**2/sqrt(16) = 0.16/4
        (2.0, 0.1, 282.842712474619),  # 4e4*0.1**2/sqrt(2) = 400/1.41421356237
        (1e-4, 0.3, 360000.0),  # 4e4*0.3**2/sqrt(1e-4) = 3600/0.01
        (1e6, 2.0, 160.0),  # 4e4*2**2/sqrt(1e6) = 160000/1000
    ],
)
def test_documented_equation(K, D, expected):
    assert K_to_Kv(K, D) == pytest.approx(expected, rel=1e-12, abs=0)


def test_docstring_example():
    # 4e4*0.015**2 = 9; sqrt(15.15337460039990) = 9/2.312; result = 2.312
    assert K_to_Kv(15.15337460039990, 0.015) == pytest.approx(2.312, rel=1e-12, abs=0)


def test_integer_inputs():
    # 4e4*sqrt(2**4/4) = 4e4*2 = 80000
    assert K_to_Kv(4, 2) == pytest.approx(80000.0, rel=1e-12, abs=0)


def test_doubling_diameter_quadruples_Kv():
    # Kv is proportional to D**2, so (2D/D)**2 = 4
    assert K_to_Kv(3.0, 0.2) == pytest.approx(4.0 * K_to_Kv(3.0, 0.1), rel=1e-12, abs=0)


def test_quadrupling_K_halves_Kv():
    # Kv is proportional to 1/sqrt(K), so 1/sqrt(4) = 0.5
    assert K_to_Kv(12.0, 0.1) == pytest.approx(0.5 * K_to_Kv(3.0, 0.1), rel=1e-12, abs=0)


def test_consistent_with_pressure_drop_definition():
    K, D = 7.5, 0.08
    rho = 999.29744568  # kg/m^3, as documented
    # dP = 1 bar = 1e5 Pa = 0.5*rho*V**2*K, so V = sqrt(2e5/(rho*K))
    V = np.sqrt(2e5 / (rho * K))
    # Kv = V*(pi/4)*D**2*3600 in m^3/hr
    expected = V * np.pi / 4 * D**2 * 3600
    assert K_to_Kv(K, D) == pytest.approx(expected, rel=1e-7, abs=0)

# NOT SETTLED: K = 0 makes the documented equation divide by zero; should the function raise an error or return infinity?
