import astropy.units as u
import numpy as np
import pytest
from astropy.constants import c, e, k_B, m_e, m_p

from plasmapy.formulary.lengths import gyroradius

M_P = m_p.value  # 1.67262e-27 kg
M_E = m_e.value  # 9.10938e-31 kg
Q = e.value  # 1.602177e-19 C
K = k_B.value  # 1.380649e-23 J/K
C = c.value  # 299792458 m/s
M_D = 3.3435837724e-27  # deuteron mass, kg
M_T = 5.0073567446e-27  # triton mass, kg
M_ALPHA = 6.6446573357e-27  # alpha particle mass, kg


def gamma_of(v):
    return 1 / np.sqrt(1 - (v / C) ** 2)


def check(result, expected_m, rtol=1e-6):
    assert isinstance(result, u.Quantity)
    assert result.unit == u.m
    np.testing.assert_allclose(result.value, expected_m, rtol=rtol)


@pytest.mark.parametrize("relativistic", [True, False])
def test_slow_proton_with_vperp(relativistic):
    v = 1e5
    # r = gamma m v / (e B); m v / (e B) = 1.67262e-27*1e5/(1.602177e-19*1) = 1.0440e-3 m
    gamma = gamma_of(v) if relativistic else 1.0
    expected = gamma * M_P * v / (Q * 1.0)
    result = gyroradius(1 * u.T, "p+", Vperp=v * u.m / u.s, relativistic=relativistic)
    check(result, expected)


def test_relativistic_is_default():
    v = 0.99 * C
    # gamma = 1/sqrt(1-0.99^2) = 7.0888; m v/(eB) = 3.09844e9 m; product = 2.19643e10 m
    expected = gamma_of(v) * M_P * v / (Q * 1e-9)  # 10 uG = 1e-9 T
    check(gyroradius(10 * u.uG, "p+", Vperp=0.99 * c), expected)
    check(gyroradius(10 * u.uG, "p+", Vperp=0.99 * c), 2.19642688e10)


def test_nonrelativistic_fast_proton():
    # 1.67262e-27*0.99*299792458/(1.602177e-19*1e-9) = 3.09844e9 m
    result = gyroradius(10 * u.uG, "p+", Vperp=0.99 * c, relativistic=False)
    check(result, 3.09844141e9)


def test_electron_radius_is_positive():
    v = 1e6
    # 9.10938e-31*1e6/(1.602177e-19*0.01) = 5.6856e-4 m (uses |q|)
    expected = gamma_of(v) * M_E * v / (Q * 0.01)
    check(gyroradius(0.01 * u.T, "e-", Vperp=v * u.m / u.s), expected)


def test_solar_corona_temperature():
    # v = sqrt(2 k T / m) = sqrt(2*1.380649e-23*1e6/1.67262e-27) = 1.28486e5 m/s
    v = np.sqrt(2 * K * 1e6 / M_P)
    # r = gamma m v/(e*0.2) = 6.706e-3 m
    expected = gamma_of(v) * M_P * v / (Q * 0.2)
    check(gyroradius(0.2 * u.T, "p+", T=1e6 * u.K), expected)


def test_temperature_nonrelativistic():
    # v = sqrt(2 k T/m_e) = sqrt(2*1.380649e-23*1e7/9.10938e-31) = 1.7411e7 m/s
    v = np.sqrt(2 * K * 1e7 / M_E)
    # r = m v/(e B) = 9.10938e-31*1.7411e7/(1.602177e-19*2) = 4.949e-5 m
    expected = M_E * v / (Q * 2)
    check(gyroradius(2 * u.T, "e-", T=1e7 * u.K, relativistic=False), expected)


def test_deuteron_and_triton_energy_temperature():
    masses = np.array([M_D, M_T])
    # kT = 13000*1.602177e-19 = 2.08283e-15 J; v = sqrt(2 kT/m)
    v = np.sqrt(2 * 13000 * Q / masses)
    # r = gamma m v/(e*5) = [4.66e-3, 5.70e-3] m
    expected = gamma_of(v) * masses * v / (Q * 5)
    check(gyroradius(5 * u.T, ["D+", "T+"], T=13 * u.keV), expected)


def test_kelvin_and_ev_temperatures_agree():
    # 100 eV corresponds to 100*e/k_B = 1.16045e6 K
    from_ev = gyroradius(1 * u.T, "p+", T=100 * u.eV)
    from_k = gyroradius(1 * u.T, "p+", T=(100 * Q / K) * u.K)
    check(from_ev, from_k.value)


def test_lorentzfactor_cosmic_ray():
    gamma = 3e6
    # v = c sqrt(1-1/gamma^2); r = gamma m v/(eB) = m c sqrt(gamma^2-1)/(eB)
    # = 3.12974e9 * 3e6 = 9.389e15 m = 0.30428 pc
    expected = M_P * C * np.sqrt(gamma**2 - 1) / (Q * 1e-9)
    result = gyroradius(10 * u.uG, "p+", lorentzfactor=gamma)
    check(result, expected)
    np.testing.assert_allclose(result.to_value(u.pc), 0.30428378, rtol=1e-6)


def test_lorentzfactor_array():
    gamma = np.array([2.0, 10.0])
    # m c sqrt(gamma^2-1)/(eB), m c/(e*1 T) = 3.1297 m -> [5.421, 31.14] m
    expected = M_P * C * np.sqrt(gamma**2 - 1) / (Q * 1.0)
    check(gyroradius(1 * u.T, "p+", lorentzfactor=gamma), expected)


def test_magnetic_field_array():
    B = np.array([1.0, 2.0, 4.0])
    v = 1e5
    # 1.0440e-3 m / [1, 2, 4]
    expected = gamma_of(v) * M_P * v / (Q * B)
    check(gyroradius(B * u.T, "p+", Vperp=v * u.m / u.s), expected)


def test_gauss_and_km_per_s_are_converted():
    # 1e4 G = 1 T, 100 km/s = 1e5 m/s -> 1.0440e-3 m
    expected = gamma_of(1e5) * M_P * 1e5 / Q
    check(gyroradius(1e4 * u.G, "p+", Vperp=100 * u.km / u.s), expected)


def test_singly_ionized_helium():
    v = 1e5
    # m(He-4 1+) = m_alpha + m_e = 6.64557e-27 kg; r = m v/(eB) = 4.148e-3 m
    expected = gamma_of(v) * (M_ALPHA + M_E) * v / Q
    check(gyroradius(1 * u.T, "He-4 1+", Vperp=v * u.m / u.s), expected)


def test_mass_numb_and_Z_keywords():
    v = 1e5
    # alpha: 6.64466e-27*1e5/(2*1.602177e-19*1) = 2.0736e-3 m
    expected = gamma_of(v) * M_ALPHA * v / (2 * Q)
    result = gyroradius(1 * u.T, "He", mass_numb=4, Z=2, Vperp=v * u.m / u.s)
    check(result, expected)


@pytest.mark.parametrize("alias_name", ["rc_", "rhoc_"])
def test_aliases(alias_name):
    import plasmapy.formulary.lengths as lengths

    alias = getattr(lengths, alias_name)
    # same as gyroradius: about 1.0440e-3 m
    expected = gamma_of(1e5) * M_P * 1e5 / Q
    check(alias(1 * u.T, "p+", Vperp=1e5 * u.m / u.s), expected)


def test_unitless_B_assumed_tesla():
    # B = 1 T -> about 1.0440e-3 m
    expected = gamma_of(1e5) * M_P * 1e5 / Q
    with pytest.warns(u.UnitsWarning):
        result = gyroradius(1.0, "p+", Vperp=1e5 * u.m / u.s)
    check(result, expected)


def test_unitless_Vperp_assumed_si():
    # v = 1e5 m/s -> about 1.0440e-3 m
    expected = gamma_of(1e5) * M_P * 1e5 / Q
    with pytest.warns(u.UnitsWarning):
        result = gyroradius(1 * u.T, "p+", Vperp=1e5)
    check(result, expected)


def test_unitless_T_assumed_kelvin():
    v = np.sqrt(2 * K * 1e6 / M_P)  # 1.28486e5 m/s
    # r = gamma m v/(e*1) = 1.341e-3 m
    expected = gamma_of(v) * M_P * v / Q
    with pytest.warns(u.UnitsWarning):
        result = gyroradius(1 * u.T, "p+", T=1e6)
    check(result, expected)


@pytest.mark.parametrize(
    "B, kwargs",
    [
        (1 * u.m, {"Vperp": 1e5 * u.m / u.s}),
        (1 * u.T, {"Vperp": 1e5 * u.s}),
        (1 * u.T, {"T": 1e5 * u.m}),
    ],
)
def test_wrong_units_raise(B, kwargs):
    with pytest.raises(u.UnitConversionError):
        gyroradius(B, "p+", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"Vperp": 1e5 * u.m / u.s, "T": 1e6 * u.K},
        {"Vperp": 1e5 * u.m / u.s, "lorentzfactor": 2.0},
        {"T": 1e6 * u.K, "lorentzfactor": 2.0},
        {"lorentzfactor": 0.5},
        {"Vperp": 4e8 * u.m / u.s},
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        gyroradius(1 * u.T, "p+", **kwargs)


# LOOKS WRONG: lorentzfactor is the one "corresponding to the direction perpendicular to the magnetic field" (and is inferred from Vperp), I would expect gamma from the total speed, because relativistic momentum p_perp = gamma_total m V_perp depends on any parallel velocity too.
# LOOKS WRONG: T sets Vperp to the most probable thermal speed (the examples imply sqrt(2kT/m), the 3D speed), I would expect sqrt(kT/m) for a perpendicular component, because V_perp follows a 2D Maxwellian.
# NOT SETTLED: lorentzfactor with relativistic=False could give m V/(|q|B) with V derived from the Lorentz factor or be rejected; which is intended?
# NOT SETTLED: a negative Vperp could be treated as a speed (positive radius) or as invalid; which is intended?
