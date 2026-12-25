import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.cpw import CPW

DS = "djordjevicsvensson"
INV = "frequencyinvariant"


@pytest.fixture
def cpw():
    return CPW(frequency=Frequency(1, 10, 3, unit="GHz"))


def ds_reference(ep_r, tand, f_low, f_high, f_epr_tand, f):
    """Djordjevic/Svensson wideband Debye model, as published.

    eps(f) = eps_inf + A * ln((f_high + j f) / (f_low + j f))
    with eps(f_epr_tand) = ep_r * (1 - j tand).
    """
    k_meas = np.log((f_high + 1j * f_epr_tand) / (f_low + 1j * f_epr_tand))
    a = -ep_r * tand / k_meas.imag
    eps_inf = ep_r - a * k_meas.real
    eps = eps_inf + a * np.log((f_high + 1j * f) / (f_low + 1j * f))
    return eps.real, -eps.imag / eps.real


@pytest.mark.parametrize("diel", [DS, INV])
def test_values_at_measurement_frequency_are_the_inputs(cpw, diel):
    ep, td = cpw.analyse_dielectric(4.5, 0.02, 1e3, 1e12, 1e9, np.array([1e9]), diel)
    # By definition, ep_r is the value at f_epr_tand: 4.5
    np.testing.assert_allclose(ep, 4.5, rtol=1e-10)
    # By definition, tand is the value at f_epr_tand: 0.02
    np.testing.assert_allclose(td, 0.02, rtol=1e-10)


def test_frequency_invariant_is_constant(cpw):
    f = np.array([1.0, 1e3, 1e6, 1e9, 1e11, 1e13])
    ep, td = cpw.analyse_dielectric(4.5, 0.02, 1e3, 1e12, 1e9, f, INV)
    # Frequency invariant: ep_r(f) = 4.5 at every f
    np.testing.assert_allclose(ep * np.ones_like(f), np.full(f.shape, 4.5))
    # Frequency invariant: tand(f) = 0.02 at every f
    np.testing.assert_allclose(td * np.ones_like(f), np.full(f.shape, 0.02))


def test_djordjevic_svensson_hand_computed_values(cpw):
    f = np.array([1e6, 1e9, 1e11])
    ep, td = cpw.analyse_dielectric(4.5, 0.02, 1e3, 1e12, 1e9, f, DS)
    # k(f) = ln((1e12 + jf) / (1e3 + jf))
    # k(1e9) = 6.907756 - j1.569795
    # A = 4.5 * 0.02 / 1.569795 = 0.0573323
    # eps_inf = 4.5 - 0.0573323 * 6.907756 = 4.1039624
    expected_ep = [
        4.8960375,  # 4.1039624 + 0.0573323 * 13.815510
        4.5,        # measurement point
        4.2362601,  # 4.1039624 + 0.0573323 * 2.307560
    ]
    expected_td = [
        0.0183822,  # 0.0573323 * 1.569795 / 4.8960375
        0.02,       # measurement point
        0.0199098,  # 0.0573323 * 1.471128 / 4.2362601
    ]
    np.testing.assert_allclose(ep, expected_ep, rtol=1e-6)
    np.testing.assert_allclose(td, expected_td, rtol=1e-5)


@pytest.mark.parametrize(
    "ep_r, tand, f_low, f_high, f_meas",
    [
        (2.2, 0.001, 1e3, 1e12, 1e9),
        (9.8, 0.05, 1e4, 1e11, 5e9),
        (4.3, 0.015, 1e2, 1e13, 1e6),
    ],
)
def test_djordjevic_svensson_matches_published_model(cpw, ep_r, tand, f_low, f_high, f_meas):
    f = np.logspace(3, 11, 17)
    ep, td = cpw.analyse_dielectric(ep_r, tand, f_low, f_high, f_meas, f, DS)
    # eps_inf + A ln((f_high + jf)/(f_low + jf)), fitted at f_meas (see helper)
    expected_ep, expected_td = ds_reference(ep_r, tand, f_low, f_high, f_meas, f)
    np.testing.assert_allclose(ep, expected_ep, rtol=1e-9)
    np.testing.assert_allclose(td, expected_td, rtol=1e-9)


def test_djordjevic_svensson_returns_arrays_matching_frequency(cpw):
    f = np.linspace(1e9, 10e9, 7)
    ep, td = cpw.analyse_dielectric(4.5, 0.02, 1e3, 1e12, 1e9, f, DS)
    assert isinstance(ep, np.ndarray)
    assert isinstance(td, np.ndarray)
    # one value for each of the 7 frequencies
    assert ep.shape == (7,)
    assert td.shape == (7,)


def test_djordjevic_svensson_permittivity_decreases_with_frequency(cpw):
    f = np.logspace(1, 14, 40)
    ep, td = cpw.analyse_dielectric(4.5, 0.02, 1e3, 1e12, 1e9, f, DS)
    # A passive causal Debye dielectric has d(eps')/df < 0 and tand > 0
    assert np.all(np.diff(ep) < 0)
    assert np.all(td > 0)


def test_lossless_dielectric_has_no_dispersion(cpw):
    f = np.logspace(2, 13, 12)
    ep, td = cpw.analyse_dielectric(4.5, 0.0, 1e3, 1e12, 1e9, f, DS)
    # tand = 0 gives A = 0, so eps(f) = eps_inf = 4.5
    np.testing.assert_allclose(ep, 4.5, rtol=1e-12)
    # A = 0 gives no imaginary part
    np.testing.assert_allclose(td, 0.0, atol=1e-12)


# LOOKS WRONG: `rho` is given as resistivity in "ohm / m", expected ohm·m, because resistivity (copper 1.68e-8) has units of resistance times length.
# LOOKS WRONG: the CPW class says the Djordjevic/Svensson model gives a more realistic "microstrip" response, expected "coplanar waveguide", because this class models CPW.
# LOOKS WRONG: the class says a compatibility mode mimics QUCS or Keysight ADS, but `compatibility_mode` documents only 'qucs', so either the ADS option is missing or the statement is too broad.
# NOT SETTLED: the return type is given as ndarray, but should 'frequencyinvariant' with scalar `ep_r` and `tand` return arrays shaped like `f`, or the scalars unchanged?
