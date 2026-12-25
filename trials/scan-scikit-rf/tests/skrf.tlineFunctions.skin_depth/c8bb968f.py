import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.tlineFunctions import skin_depth

# mu_0 = 4*pi*1e-7 H/m (the CODATA value differs by less than 1e-9 relative)
MU_0 = 4e-7 * np.pi
RTOL = 1e-6


def test_copper_at_1_ghz():
    # pi*f*mu_r*mu_0 = pi*1e9*1*4*pi*1e-7 = 400*pi^2 = 3947.841760
    # delta = sqrt(1.68e-8 / 3947.841760) = sqrt(4.255490e-12) = 2.062884e-6 m
    assert_allclose(skin_depth(1e9, 1.68e-8, 1), 2.062884e-6, rtol=1e-5)


def test_copper_at_60_hz():
    # pi*60*4*pi*1e-7 = 2.368705e-4
    # delta = sqrt(1.68e-8 / 2.368705e-4) = sqrt(7.092483e-5) = 8.421688e-3 m
    assert_allclose(skin_depth(60.0, 1.68e-8, 1.0), 8.421688e-3, rtol=1e-5)


def test_magnetic_material():
    # pi*1e6*100*4*pi*1e-7 = 40*pi^2
    # delta = sqrt(1e-7 / (40*pi^2)) = 1e-4 / (2*pi) = 1.591549e-5 m
    assert_allclose(skin_depth(1e6, 1e-7, 100.0), 1e-4 / (2 * np.pi), rtol=RTOL)


@pytest.mark.parametrize(
    "f, rho, mu_r",
    [
        (1.0, 1.0, 1.0),
        (50.0, 2.65e-8, 1.0),
        (2.4e9, 1.59e-8, 0.999991),
        (1e5, 9.7e-8, 5000.0),
        (3e11, 2.44e-8, 1.0),
        (1e3, 0.2, 1.0),
    ],
)
def test_matches_documented_formula(f, rho, mu_r):
    # delta = sqrt(rho / (pi * f * mu_r * mu_0))
    expected = np.sqrt(rho / (np.pi * f * mu_r * MU_0))
    assert_allclose(skin_depth(f, rho, mu_r), expected, rtol=RTOL)


def test_integer_inputs():
    # pi*1000*1*4*pi*1e-7 = 4*pi^2*1e-4
    # delta = sqrt(1 / (4*pi^2*1e-4)) = 100 / (2*pi) = 15.915494 m
    assert_allclose(skin_depth(1000, 1, 1), 100 / (2 * np.pi), rtol=RTOL)


def test_array_frequency():
    f = np.array([1e6, 4e6, 1e8])
    # rho=1e-7, mu_r=1: delta = sqrt(1e-7 / (4*pi^2*1e-7*f)) = 1 / (2*pi*sqrt(f))
    # sqrt(f) = 1e3, 2e3, 1e4
    expected = np.array([1 / (2e3 * np.pi), 1 / (4e3 * np.pi), 1 / (2e4 * np.pi)])
    result = skin_depth(f, 1e-7, 1.0)
    assert np.shape(result) == (3,)
    assert_allclose(result, expected, rtol=RTOL)


def test_array_resistivity():
    rho = np.array([1e-7, 4e-7, 9e-7])
    # f=1e6, mu_r=1: delta = sqrt(rho / (0.4*pi^2)*1)
    # = 1/(2000*pi), 2/(2000*pi), 3/(2000*pi)
    expected = np.array([1.0, 2.0, 3.0]) / (2000 * np.pi)
    assert_allclose(skin_depth(1e6, rho, 1.0), expected, rtol=RTOL)


def test_array_permeability():
    mu_r = np.array([1.0, 4.0, 100.0])
    # f=1e6, rho=1e-7: delta = 1 / (2000*pi*sqrt(mu_r)); sqrt(mu_r) = 1, 2, 10
    expected = np.array([1.0, 0.5, 0.1]) / (2000 * np.pi)
    assert_allclose(skin_depth(1e6, 1e-7, mu_r), expected, rtol=RTOL)


def test_all_array_inputs_elementwise():
    f = np.array([1e6, 4e6])
    rho = np.array([1e-7, 16e-7])
    mu_r = np.array([1.0, 100.0])
    # element 0: 1/(2000*pi)
    # element 1: (1/(2000*pi)) * sqrt(16 / (4*100)) = 0.2/(2000*pi)
    expected = np.array([1.0, 0.2]) / (2000 * np.pi)
    assert_allclose(skin_depth(f, rho, mu_r), expected, rtol=RTOL)
