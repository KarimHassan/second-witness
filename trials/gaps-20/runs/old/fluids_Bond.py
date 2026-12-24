import numpy as np
import pytest

from fluids.core import Bond

# The documented example (665187.2339558573) corresponds to standard gravity,
# g = 9.80665 m/s^2:
# 9.80665 * (1000 - 1.2) * 2**2 / 0.0589 = 39179.52808 / 0.0589


def test_documented_example():
    # 9.80665 * 998.8 * 4 / 0.0589 = 665187.2339558573
    assert Bond(1000.0, 1.2, 0.0589, 2.0) == pytest.approx(665187.2339558573, rel=1e-12)


def test_unit_inputs_give_standard_gravity():
    # 9.80665 * (1 - 0) * 1**2 / 1 = 9.80665
    assert Bond(1.0, 0.0, 1.0, 1.0) == pytest.approx(9.80665, rel=1e-12)


def test_water_air_millimetre_length():
    # 9.80665 * 998.8 = 9794.88202
    # 9794.88202 * 0.001**2 / 0.072 = 9794.88202 / 72000
    assert Bond(1000.0, 1.2, 0.072, 0.001) == pytest.approx(9794.88202 / 72000, rel=1e-12)


def test_dense_gas_case():
    # 9.80665 * (800 - 10) = 7747.2535
    # 7747.2535 * 0.05**2 / 0.02 = 19.36813375 / 0.02 = 968.4066875
    assert Bond(800.0, 10.0, 0.02, 0.05) == pytest.approx(968.4066875, rel=1e-12)


def test_equal_densities_give_zero():
    # 9.80665 * (500 - 500) * 1**2 / 0.05 = 0
    assert Bond(500.0, 500.0, 0.05, 1.0) == 0.0


def test_zero_length_gives_zero():
    # 9.80665 * 998.8 * 0**2 / 0.072 = 0
    assert Bond(1000.0, 1.2, 0.072, 0.0) == 0.0


def test_quadratic_in_length():
    # (0.02 / 0.01)**2 = 4
    ratio = Bond(1000.0, 1.2, 0.072, 0.02) / Bond(1000.0, 1.2, 0.072, 0.01)
    assert ratio == pytest.approx(4.0, rel=1e-12)


def test_inverse_in_surface_tension():
    # 0.03 / 0.06 = 0.5
    ratio = Bond(1000.0, 1.2, 0.06, 0.01) / Bond(1000.0, 1.2, 0.03, 0.01)
    assert ratio == pytest.approx(0.5, rel=1e-12)


def test_depends_on_density_difference():
    # 1000 - 100 = 900 and 950 - 50 = 900
    # 9.80665 * 900 * 0.1**2 / 0.05 = 88.25985 / 0.05 = 1765.197
    values = np.array([Bond(1000.0, 100.0, 0.05, 0.1), Bond(950.0, 50.0, 0.05, 0.1)])
    np.testing.assert_allclose(values, 1765.197, rtol=1e-12)

# NOT SETTLED: At zero surface tension (e.g. at the critical point), should the function raise, or return infinity (or NaN when the densities are also equal)?
