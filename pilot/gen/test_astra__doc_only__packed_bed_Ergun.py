# generated: astra / doc-only / packed_bed.Ergun
import numpy as np
import pytest

from fluids.packed_bed import Ergun


def test_documented_example():
    # 150*0.001*0.6**2*0.001/(0.4**3*0.0008**2) = 1318.359375
    # 1.75*0.6*1000*0.001**2/(0.4**3*0.0008) = 20.5078125
    expected = 1338.8671875  # 1318.359375 + 20.5078125
    actual = Ergun(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "vs, expected",
    [
        (0.001, 3.7),  # 3000*0.001 + 700000*0.001**2 = 3 + 0.7
        (0.01, 100.0),  # 3000*0.01 + 700000*0.01**2 = 30 + 70
        (0.1, 7300.0),  # 3000*0.1 + 700000*0.1**2 = 300 + 7000
    ],
)
def test_velocity_dependence(vs, expected):
    # Laminar coefficient = 150*0.001*0.5**2/(0.5**3*0.01**2) = 3000
    # Inertial coefficient = 1.75*0.5*1000/(0.5**3*0.01) = 700000
    actual = Ergun(dp=0.01, voidage=0.5, vs=vs, rho=1000.0, mu=0.001)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "length, expected",
    [
        (0.25, 1825.0),  # (300 + 7000)*0.25
        (1.0, 7300.0),  # (300 + 7000)*1.0
        (2.5, 18250.0),  # (300 + 7000)*2.5
    ],
)
def test_bed_length_dependence(length, expected):
    # Laminar drop per meter = 150*0.001*0.5**2*0.1/(0.5**3*0.01**2) = 300
    # Inertial drop per meter = 1.75*0.5*1000*0.1**2/(0.5**3*0.01) = 7000
    actual = Ergun(0.01, 0.5, 0.1, 1000.0, 0.001, L=length)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_low_voidage_viscous_liquid():
    # Laminar drop per meter = 150*0.004*0.75**2*0.02/(0.25**3*0.004**2) = 27000
    # Inertial drop per meter = 1.75*0.75*800*0.02**2/(0.25**3*0.004) = 6720
    expected = 20232.0  # (27000 + 6720)*0.6
    actual = Ergun(dp=0.004, voidage=0.25, vs=0.02, rho=800.0, mu=0.004, L=0.6)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_gas_pressure_drop_from_friction_factor():
    # Re = 1.2*0.3*0.002/0.000018 = 40
    # fp = (150 + 1.75*40/0.4)*0.4**2/(0.6**3*40) = 325/54
    expected = 487.5  # (325/54)*1.2*0.3**2*1.5/0.002
    actual = Ergun(dp=0.002, voidage=0.6, vs=0.3, rho=1.2, mu=1.8e-5, L=1.5)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "dp, expected",
    [
        (0.0025, 760.0),  # 0.003/0.0025**2 + 0.7/0.0025 = 480 + 280
        (0.005, 260.0),  # 0.003/0.005**2 + 0.7/0.005 = 120 + 140
        (0.01, 100.0),  # 0.003/0.01**2 + 0.7/0.01 = 30 + 70
        (0.02, 42.5),  # 0.003/0.02**2 + 0.7/0.02 = 7.5 + 35
    ],
)
def test_particle_diameter_dependence(dp, expected):
    # Laminar numerator after dividing by voidage**3 = 150*0.001*0.5**2*0.01/0.5**3 = 0.003
    # Inertial numerator after dividing by voidage**3 = 1.75*0.5*1000*0.01**2/0.5**3 = 0.7
    actual = Ergun(dp=dp, voidage=0.5, vs=0.01, rho=1000.0, mu=0.001)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
