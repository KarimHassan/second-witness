import astropy.units as u
import numpy as np
import pytest
from astropy import constants as const

from plasmapy.formulary.lengths import gyroradius

C = const.c.si.value  # 299792458 m/s
E = const.e.si.value  # 1.602176634e-19 C
KB = const.k_B.si.value  # 1.380649e-23 J/K
MP = const.m_p.si.value  # 1.67262192e-27 kg
ME = const.m_e.si.value  # 9.1093837e-31 kg
MD = 3.3435838e-27  # deuteron mass, kg
MT = 5.0073567e-27  # triton mass, kg


def gamma_of(v):
    return 1 / np.sqrt(1 - (v / C) ** 2)


def test_returns_quantity_in_metres():
    result = gyroradius(1 * u.T, "p+", Vperp=1e6 * u.m / u.s)
    assert isinstance(result, u.Quantity)
    assert result.unit == u.m


def test_proton_nonrelativistic_vperp():
    result = gyroradius(1 * u.T, "p+", Vperp=1e6 * u.m / u.s, relativistic=False)
    # m V / (e B) = 1.67262192e-27 * 1e6 / (1.602176634e-19 * 1) = 0.01043968 m
    assert result.value == pytest.approx(MP * 1e6 / E, rel=1e-6)


def test_proton_relativistic_is_default():
    result = gyroradius(1 * u.T, "p+", Vperp=1e8 * u.m / u.s)
    # gamma = 1/sqrt(1 - (1e8/299792458)^2) = 1.06075
    # r = gamma * 1.67262192e-27 * 1e8 / 1.602176634e-19 = 1.10739 m
    assert result.value == pytest.approx(gamma_of(1e8) * MP * 1e8 / E, rel=1e-6)


def test_electron_radius_is_positive():
    result = gyroradius(1 * u.T, "e-", Vperp=1e6 * u.m / u.s, relativistic=False)
    # m_e V / (|q| B) = 9.1093837e-31 * 1e6 / 1.602176634e-19 = 5.68563e-6 m
    assert result.value == pytest.approx(ME * 1e6 / E, rel=1e-6)


def test_magnetic_field_unit_conversion():
    result = gyroradius(1e4 * u.G, "p+", Vperp=1000 * u.km / u.s, relativistic=False)
    # 1e4 G = 1 T and 1000 km/s = 1e6 m/s, so r = 0.01043968 m
    assert result.value == pytest.approx(MP * 1e6 / E, rel=1e-6)


def test_cosmic_ray_relativistic():
    result = gyroradius(10 * u.uG, "p+", Vperp=0.99 * const.c)
    # gamma(0.99) = 7.08881; nonrelativistic r = 3.09844141e9 m
    # product = 2.19642688e10 m
    assert result.value == pytest.approx(2.19642688e10, rel=1e-6)


def test_cosmic_ray_nonrelativistic():
    result = gyroradius(10 * u.uG, "p+", Vperp=0.99 * const.c, relativistic=False)
    # 1.67262192e-27 * 0.99 * 299792458 / (1.602176634e-19 * 1e-9) = 3.09844141e9 m
    assert result.value == pytest.approx(3.09844141e9, rel=1e-6)


def test_lorentzfactor_two():
    result = gyroradius(1 * u.T, "p+", lorentzfactor=2)
    # V = c sqrt(1 - 1/4); gamma V = sqrt(3) c
    # r = sqrt(3) * 1.67262192e-27 * 299792458 / 1.602176634e-19 = 5.4209 m
    assert result.value == pytest.approx(np.sqrt(3) * MP * C / E, rel=1e-6)


def test_lorentzfactor_very_high():
    result = gyroradius(10 * u.uG, "p+", lorentzfactor=3e6).to(u.pc)
    # 3e6 * m_p c / (e * 1e-9 T) = 9.3892e15 m = 0.30428378 pc
    assert result.value == pytest.approx(0.30428378, rel=1e-6)


def test_lorentzfactor_array():
    gammas = np.array([2.0, 10.0])
    result = gyroradius(1 * u.T, "p+", lorentzfactor=gammas)
    # gamma V = c sqrt(gamma^2 - 1) = [sqrt(3), sqrt(99)] c
    # r = [5.4209, 31.140] m
    expected = np.sqrt(np.array([3.0, 99.0])) * MP * C / E
    np.testing.assert_allclose(result.value, expected, rtol=1e-6)


def test_temperature_uses_most_probable_speed():
    result = gyroradius(0.2 * u.T, "p+", T=1e6 * u.K)
    # V = sqrt(2 k T / m) = sqrt(2*1.380649e-23*1e6/1.67262192e-27) = 128486 m/s
    # r = gamma m V / (e * 0.2) = 0.0067068 m
    v = np.sqrt(2 * KB * 1e6 / MP)
    assert result.value == pytest.approx(gamma_of(v) * MP * v / (E * 0.2), rel=1e-6)


def test_temperature_nonrelativistic():
    result = gyroradius(0.2 * u.T, "p+", T=1e6 * u.K, relativistic=False)
    # 1.67262192e-27 * 128486 / (1.602176634e-19 * 0.2) = 0.0067068 m
    v = np.sqrt(2 * KB * 1e6 / MP)
    assert result.value == pytest.approx(MP * v / (E * 0.2), rel=1e-6)


def test_temperature_in_energy_units_for_multiple_particles():
    result = gyroradius(5 * u.T, ["D+", "T+"], T=13 * u.keV)
    # kT = 13000 * 1.602176634e-19 = 2.08283e-15 J
    # V = sqrt(2 kT / m); r = gamma m V / (e * 5) = [0.004659, 0.005701] m
    masses = np.array([MD, MT])
    v = np.sqrt(2 * 13000 * E / masses)
    expected = gamma_of(v) * masses * v / (E * 5)
    np.testing.assert_allclose(result.value, expected, rtol=1e-6)


def test_vperp_array():
    result = gyroradius(
        1 * u.T, "p+", Vperp=np.array([1e6, 2e6]) * u.m / u.s, relativistic=False
    )
    # r = m V / (e B) = [0.01043968, 0.02087937] m
    np.testing.assert_allclose(result.value, MP * np.array([1e6, 2e6]) / E, rtol=1e-6)


def test_mass_numb_and_Z():
    result = gyroradius(
        1 * u.T, "He", mass_numb=4, Z=1, Vperp=1e6 * u.m / u.s, relativistic=False
    )
    # m(He-4 1+) = 4.002603254 u - m_e = 6.64557e-27 kg
    # r = 6.64557e-27 * 1e6 / 1.602176634e-19 = 0.041478 m
    mass = 4.002603254 * const.u.si.value - ME
    assert result.value == pytest.approx(mass * 1e6 / E, rel=1e-5)


def test_charge_number_scales_radius():
    result = gyroradius(
        1 * u.T, "He-4 2+", Vperp=1e6 * u.m / u.s, relativistic=False
    )
    # alpha mass = 6.6446573e-27 kg
    # r = 6.6446573e-27 * 1e6 / (2 * 1.602176634e-19) = 0.020736 m
    assert result.value == pytest.approx(6.6446573e-27 * 1e6 / (2 * E), rel=1e-6)


def test_missing_B_units_warns_and_assumes_tesla():
    with pytest.warns(u.UnitsWarning):
        result = gyroradius(1.0, "p+", Vperp=1e6 * u.m / u.s, relativistic=False)
    # B = 1 T, so r = 0.01043968 m
    assert result.value == pytest.approx(MP * 1e6 / E, rel=1e-6)


def test_missing_vperp_units_warns_and_assumes_si():
    with pytest.warns(u.UnitsWarning):
        result = gyroradius(1 * u.T, "p+", Vperp=1e6, relativistic=False)
    # V = 1e6 m/s, so r = 0.01043968 m
    assert result.value == pytest.approx(MP * 1e6 / E, rel=1e-6)


def test_wrong_B_units_raises():
    with pytest.raises(u.UnitConversionError):
        gyroradius(1 * u.m, "p+", Vperp=1e6 * u.m / u.s)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"Vperp": 1e6 * u.m / u.s, "T": 1e6 * u.K},
        {"Vperp": 1e6 * u.m / u.s, "lorentzfactor": 2},
        {"T": 1e6 * u.K, "lorentzfactor": 2},
    ],
)
def test_conflicting_inputs_raise(kwargs):
    with pytest.raises((ValueError, TypeError)):
        gyroradius(1 * u.T, "p+", **kwargs)


def test_aliases():
    from plasmapy.formulary.lengths import rc_, rhoc_

    # both aliases should give m V / (e B) = 0.01043968 m
    for alias in (rc_, rhoc_):
        result = alias(1 * u.T, "p+", Vperp=1e6 * u.m / u.s, relativistic=False)
        assert result.value == pytest.approx(MP * 1e6 / E, rel=1e-6)


# LOOKS WRONG: `T` sets Vperp to the most probable Maxwellian speed (the examples match sqrt(2kT/m)), I would expect sqrt(kT/m) for a perpendicular speed, because that is the mode of the two-dimensional perpendicular Maxwellian while sqrt(2kT/m) is that of the 3D speed.
# LOOKS WRONG: `lorentzfactor` is described as corresponding to the direction perpendicular to B, I would expect the Lorentz factor of the total speed, because relativistic mass depends on all velocity components, including the parallel one.

# NOT SETTLED: `lorentzfactor` with `relativistic=False`; should this use the speed derived from the Lorentz factor in m V / (|q| B), or be rejected?
# NOT SETTLED: negative `Vperp`; is it a signed component whose magnitude should be used, a value giving a negative radius, or invalid input?
