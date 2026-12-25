import numpy as np
import pytest
from scipy.constants import mu_0, pi
from scipy.special import iv, ive, kv, kve

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial

DINT = 0.81e-3
DOUT = 5e-3
A = DINT / 2  # 0.405e-3 m
B = DOUT / 2  # 2.5e-3 m
SIGMA = 58e6


def external_l(a=A, b=B, mu_r=1.0):
    # mu0*mu_r/(2 pi)*ln(b/a); defaults: 2e-7*ln(6.17284)=2e-7*1.820159=3.64032e-7 H/m
    return mu_0 * mu_r / (2 * pi) * np.log(b / a)


def gamma(f, sigma=SIGMA, mu_r=1.0):
    # propagation constant inside a good conductor: sqrt(j w mu sigma)
    return np.sqrt(1j * 2 * pi * f * mu_0 * mu_r * sigma)


def inner_l(f, a=A, sigma=SIGMA, mu_r=1.0):
    # Schelkunoff, solid wire: Z = g/(2 pi a sigma) * I0(ga)/I1(ga); L = Im(Z)/w
    g = gamma(f, sigma, mu_r)
    z = g / (2 * pi * a * sigma) * ive(0, g * a) / ive(1, g * a)
    return z.imag / (2 * pi * f)


def outer_l_thick(f, b=B, sigma=SIGMA, mu_r=1.0):
    # Schelkunoff, infinitely thick shield: Z = g/(2 pi b sigma) * K0(gb)/K1(gb)
    g = gamma(f, sigma, mu_r)
    z = g / (2 * pi * b * sigma) * kve(0, g * b) / kve(1, g * b)
    return z.imag / (2 * pi * f)


def outer_l_tube(f, t, b=B, sigma=SIGMA):
    # Schelkunoff, shield of inner radius b and outer radius c, return current inside
    c = b + t
    g = gamma(f, sigma)
    num = iv(0, g * b) * kv(1, g * c) + kv(0, g * b) * iv(1, g * c)
    den = iv(1, g * c) * kv(1, g * b) - iv(1, g * b) * kv(1, g * c)
    z = g / (2 * pi * b * sigma) * num / den
    return z.imag / (2 * pi * f)


def single(f_hz):
    return Frequency(f_hz, f_hz, 1, unit='Hz')


def get_l(line, n):
    return np.broadcast_to(np.asarray(line.L), (n,))


@pytest.mark.parametrize('f', [1e3, 1e5, 1e6, 1e8, 1e9])
def test_schelkunoff_default_total_inductance(f):
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT)
    # 3.64032e-7 external + Im(Z_inner)/w + Im(Z_outer)/w
    expected = external_l() + inner_l(f) + outer_l_thick(f)
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=1e-6)


def test_high_frequency_skin_effect_limit():
    f = 1e10
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT)
    # Rs = sqrt(pi*1e10*4pi e-7/58e6) = 0.02609 ohm
    rs = np.sqrt(pi * f * mu_0 / SIGMA)
    # Lint = Rs/w*(1/(2 pi a)+1/(2 pi b)) = 4.152e-13*(392.98+63.66) = 1.896e-10 H/m
    lint = rs / (2 * pi * f) * (1 / (2 * pi * A) + 1 / (2 * pi * B))
    np.testing.assert_allclose(get_l(line, 1) - external_l(), lint, rtol=5e-3)


def test_tesche_high_frequency_skin_effect_limit():
    f = 1e10
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT, model='tesche')
    # Lint -> Rs/w*(1/(2 pi a)+1/(2 pi b)) = 1.896e-10 H/m
    rs = np.sqrt(pi * f * mu_0 / SIGMA)
    lint = rs / (2 * pi * f) * (1 / (2 * pi * A) + 1 / (2 * pi * B))
    np.testing.assert_allclose(get_l(line, 1) - external_l(), lint, rtol=5e-2)


@pytest.mark.parametrize('t', [0.1e-3, 0.5e-3])
def test_low_frequency_finite_shield(t):
    f = 1.0
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT, tout=t)
    c = B + t
    d = c**2 - B**2
    # tube: mu0/(2 pi d)*(c^4/d*ln(c/b) - (3c^2-b^2)/4)
    tube = mu_0 / (2 * pi * d) * (c**4 / d * np.log(c / B) - (3 * c**2 - B**2) / 4)
    # wire: mu0/(8 pi) = 5e-8 H/m
    expected = external_l() + mu_0 / (8 * pi) + tube
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=1e-5)


@pytest.mark.parametrize('f', [1e5, 1e6, 1e7])
def test_finite_shield_intermediate_frequencies(f):
    t = 0.1e-3
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT, tout=t)
    # external 3.64032e-7 + wire + tube internal inductances
    expected = external_l() + inner_l(f) + outer_l_tube(f, t)
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=1e-6)


def test_dc_drops_internal_inductance():
    line = Coaxial(Frequency(0, 1, 2, unit='GHz'), Dint=DINT, Dout=DOUT)
    L = get_l(line, 2)
    # dc: external only, 2e-7*1.820159 = 3.64032e-7 H/m
    np.testing.assert_allclose(L[0], external_l(), rtol=1e-6)
    # 1 GHz: external + internal
    expected = external_l() + inner_l(1e9) + outer_l_thick(1e9)
    np.testing.assert_allclose(L[1], expected, rtol=1e-6)


def test_frequency_vector():
    freq = Frequency(1, 101, 3, unit='MHz')
    f = np.array([1e6, 51e6, 101e6])
    line = Coaxial(freq, Dint=DINT, Dout=DOUT)
    # external + internal, evaluated at each frequency
    expected = external_l() + inner_l(f) + outer_l_thick(f)
    np.testing.assert_allclose(get_l(line, 3), expected, rtol=1e-6)


def test_vector_outer_diameter():
    freq = Frequency(1, 3, 3, unit='GHz')
    f = np.array([1e9, 2e9, 3e9])
    dout = np.array([3e-3, 4e-3, 5e-3])
    line = Coaxial(freq, Dint=DINT, Dout=dout)
    # element by element with b = dout/2
    expected = external_l(b=dout / 2) + inner_l(f) + outer_l_thick(f, b=dout / 2)
    np.testing.assert_allclose(get_l(line, 3), expected, rtol=1e-6)


def test_conductivity():
    f = 1e6
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT, sigma=1e7)
    # both conductors use sigma = 1e7 S/m
    expected = external_l() + inner_l(f, sigma=1e7) + outer_l_thick(f, sigma=1e7)
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=1e-6)


def test_dielectric_permittivity_and_loss_do_not_change_inductance():
    f = 1e9
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT, epsilon_r=4, tan_delta=0.01)
    # inductance has no dependence on permittivity
    expected = external_l() + inner_l(f) + outer_l_thick(f)
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=1e-6)


@pytest.mark.parametrize('mu_r', [2.0, 2.0 - 0.1j])
def test_dielectric_permeability(mu_r):
    f = 1e9
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT, dielectric={'mu_r': mu_r})
    # external scales with Re(mu_r): 2*3.64032e-7 = 7.28064e-7 H/m, plus internal
    expected = external_l(mu_r=2.0) + inner_l(f) + outer_l_thick(f)
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=1e-6)


def test_separate_conductor_materials():
    f = 1e8
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT,
                   inner_conductor={'sigma': 1e7, 'mu_r': 50},
                   outer_conductor={'sigma': 3e7})
    # inner: sigma=1e7, mu_r=50; outer: sigma=3e7, mu_r=1
    expected = (external_l() + inner_l(f, sigma=1e7, mu_r=50)
                + outer_l_thick(f, sigma=3e7))
    np.testing.assert_allclose(get_l(line, 1), expected, rtol=2e-3)


def test_identical_smooth_layers_equal_bulk():
    f = 1e8
    stack = [{'sigma': SIGMA, 'boundary_loc': 0},
             {'sigma': SIGMA, 'boundary_loc': 1e-6}]
    line = Coaxial(single(f), Dint=DINT, Dout=DOUT,
                   inner_conductor=stack, outer_conductor=stack)
    bulk = Coaxial(single(f), Dint=DINT, Dout=DOUT,
                   inner_conductor={'sigma': SIGMA},
                   outer_conductor={'sigma': SIGMA})
    # a boundary between equal materials has no effect
    np.testing.assert_allclose(get_l(line, 1), get_l(bulk, 1), rtol=1e-6)


# NOT SETTLED: the 'tesche' equivalent circuit is cited but not written out (only its skin-effect limit is tested); which expressions give its internal inductance at low and intermediate frequencies, especially for the shield?
