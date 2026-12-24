# generated: astra / informed / ergun-holdup
import numpy as np
import pytest

from fluids.packed_bed import Ergun


@pytest.mark.parametrize(
    "dp, voidage, vs, rho, mu, L, expected",
    [
        # 150*0.001*0.5**2*0.01/(0.5**3*0.002**2)
        # + 1.75*0.5*1000*0.01**2/(0.5**3*0.002)
        # = 750 + 350 = 1100 Pa
        (0.002, 0.5, 0.01, 1000.0, 0.001, 1.0, 1100.0),
        # 150*0.001*0.6**2*0.02*0.8/(0.4**3*0.005**2)
        # + 1.75*0.6*1000*0.02**2*0.8/(0.4**3*0.005)
        # = 540 + 1050 = 1590 Pa
        (0.005, 0.4, 0.02, 1000.0, 0.001, 0.8, 1590.0),
        # 150*1.8e-5*0.4**2*1.5*0.32/(0.6**3*0.004**2)
        # + 1.75*0.4*1.2*1.5**2*0.32/(0.6**3*0.004)
        # = 60 + 700 = 760 Pa
        (0.004, 0.6, 1.5, 1.2, 1.8e-5, 0.32, 760.0),
        # 150*0.002*0.5**2*0.005*2/(0.5**3*0.001**2)
        # + 1.75*0.5*800*0.005**2*2/(0.5**3*0.001)
        # = 6000 + 280 = 6280 Pa
        (0.001, 0.5, 0.005, 800.0, 0.002, 2.0, 6280.0),
    ],
)
def test_ergun_pressure_drop(dp, voidage, vs, rho, mu, L, expected):
    actual = Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_ergun_default_length():
    # L = 1 m
    # 150*0.001*0.6**2*0.001/(0.4**3*0.0008**2)
    # + 1.75*0.6*1000*0.001**2/(0.4**3*0.0008)
    # = 1318.359375 + 20.5078125 = 1338.8671875 Pa
    expected = 1338.8671875
    actual = Ergun(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_ergun_from_dimensionless_friction_factor():
    # Re = 1000*0.1*0.01/0.001 = 1000
    # fp = (150 + 1.75*1000/0.5)*0.5**2/(0.5**3*1000) = 7.3
    # dP = fp*rho*vs**2*L/dp = 7.3*1000*0.1**2*1/0.01 = 7300 Pa
    expected = 7300.0
    actual = Ergun(dp=0.01, voidage=0.5, vs=0.1, rho=1000.0, mu=0.001, L=1.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
