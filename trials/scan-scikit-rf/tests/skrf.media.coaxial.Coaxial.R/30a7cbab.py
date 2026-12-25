import numpy as np
import pytest
from scipy.constants import mu_0
from scipy.special import iv, ive, kv, kve

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial

DINT = 1e-3
DOUT = 5e-3
A = DINT / 2  # 0.5e-3 m
B = DOUT / 2  # 2.5e-3 m
SIGMA = 58e6


def freq(f):
    return Frequency(f, f, 1, unit="Hz")


def resistance(f, **kw):
    params = dict(Dint=DINT, Dout=DOUT)
    params.update(kw)
    return np.atleast_1d(Coaxial(freq(f), **params).R)


def k_metal(f, sigma=SIGMA, mu_r=1):
    # k = sqrt(j*2*pi*f*mu0*mu_r*sigma)
    return np.sqrt(2j * np.pi * f * mu_0 * mu_r * sigma)


def r_inner(f, a=A, sigma=SIGMA, mu_r=1):
    # Schelkunoff solid wire: Z = k/(2*pi*a*sigma) * I0(ka)/I1(ka)
    k = k_metal(f, sigma, mu_r)
    return np.real(k / (2 * np.pi * a * sigma) * ive(0, k * a) / ive(1, k * a))


def r_outer_thick(f, b=B, sigma=SIGMA):
    # Infinitely thick shield: Z = k/(2*pi*b*sigma) * K0(kb)/K1(kb)
    k = k_metal(f, sigma)
    return np.real(k / (2 * np.pi * b * sigma) * kve(0, k * b) / kve(1, k * b))


def r_outer_finite(f, t, b=B, sigma=SIGMA):
    # Schelkunoff tube, return current on the inner surface, c = b + t:
    # Z = k/(2 pi b sigma) * [I0(kb)K1(kc) + K0(kb)I1(kc)] / [I1(kc)K1(kb) - I1(kb)K1(kc)]
    k = k_metal(f, sigma)
    kb, kc = k * b, k * (b + t)
    num = iv(0, kb) * kv(1, kc) + kv(0, kb) * iv(1, kc)
    den = iv(1, kc) * kv(1, kb) - iv(1, kb) * kv(1, kc)
    return np.real(k / (2 * np.pi * b * sigma) * num / den)


def r_skin(f, sigma=SIGMA):
    # Rs = sqrt(pi*f*mu0/sigma); R = Rs/(2*pi) * (1/a + 1/b)
    return np.sqrt(np.pi * f * mu_0 / sigma) / (2 * np.pi) * (1 / A + 1 / B)


@pytest.mark.parametrize("f", [1e3, 1e5, 1e6, 1e8, 1e9])
def test_schelkunoff_thick_shield_matches_bessel_solution(f):
    # expected = inner wire term + thick shield term
    expected = r_inner(f) + r_outer_thick(f)
    assert resistance(f)[0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("f", [1e3, 1e5, 1e6])
def test_schelkunoff_finite_shield_matches_bessel_solution(f):
    t = 0.2e-3
    # expected = inner wire term + tube of wall t
    expected = r_inner(f) + r_outer_finite(f, t)
    assert resistance(f, tout=t)[0] == pytest.approx(expected, rel=1e-3)


def test_dc_resistance_thick_shield_is_inner_only():
    # 1/(58e6*pi*(0.5e-3)^2) = 0.021952 ohm/m; infinite shield adds nothing at dc
    expected = 1 / (SIGMA * np.pi * A**2)
    assert resistance(1.0)[0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("model", ["schelkunoff", "tesche"])
def test_dc_resistance_with_thin_shield(model):
    t = 0.1e-3
    # inner 1/(sigma*pi*a^2) = 0.021952
    # outer 1/(sigma*pi*((b+t)^2-b^2)) = 0.010765; sum = 0.032717 ohm/m
    # rel=3% allows a thin-wall approximation of the shield area
    expected = 1 / (SIGMA * np.pi * A**2) + 1 / (SIGMA * np.pi * ((B + t) ** 2 - B**2))
    assert resistance(1.0, tout=t, model=model)[0] == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize("model", ["schelkunoff", "tesche"])
def test_high_frequency_skin_effect(model):
    # f=10 GHz: Rs=0.026090 ohm; Rs/(2 pi)*(2000+400) = 9.966 ohm/m
    assert resistance(10e9, model=model)[0] == pytest.approx(r_skin(10e9), rel=0.01)


def test_default_model_is_schelkunoff():
    assert resistance(1e5)[0] == pytest.approx(resistance(1e5, model="schelkunoff")[0], rel=1e-12)


def test_default_sigma_is_annealed_copper():
    assert resistance(1e6)[0] == pytest.approx(resistance(1e6, sigma=58e6)[0], rel=1e-12)


def test_frequency_vector_gives_one_value_per_point():
    f = Frequency(1, 5, 5, unit="GHz")
    r = Coaxial(f, Dint=DINT, Dout=DOUT).R
    # each point: inner + thick shield Bessel terms at 1..5 GHz
    expected = r_inner(f.f) + r_outer_thick(f.f)
    assert r.shape == (5,)
    np.testing.assert_allclose(r, expected, rtol=1e-3)


def test_vector_diameters():
    f = Frequency(1, 3, 3, unit="MHz")
    dint = np.array([0.8e-3, 1e-3, 1.2e-3])
    r = Coaxial(f, Dint=dint, Dout=np.full(3, DOUT)).R
    # element i uses a = dint[i]/2 at f[i]
    expected = r_inner(f.f, a=dint / 2) + r_outer_thick(f.f)
    np.testing.assert_allclose(r, expected, rtol=1e-3)


def test_dielectric_loss_tangent_does_not_change_r():
    assert resistance(1e9, epsilon_r=2.3, tan_delta=0.1)[0] == pytest.approx(
        resistance(1e9)[0], rel=1e-9
    )


def test_magnetic_loss_of_filling_adds_series_resistance():
    f = 1e9
    lossy = resistance(f, dielectric={"mu_r": 2 - 0.1j})[0]
    lossless = resistance(f, dielectric={"mu_r": 2})[0]
    # Re[j w mu0 (2-0.1j) ln(b/a)/(2 pi)] = w*mu0*0.1*ln(5)/(2 pi)
    # = 2 pi 1e9 * 4 pi e-7 * 0.1 * 1.60944 / (2 pi) = 202.25 ohm/m
    expected = 2 * np.pi * f * mu_0 * 0.1 * np.log(B / A) / (2 * np.pi)
    assert lossy - lossless == pytest.approx(expected, rel=1e-6)


def test_conductor_dicts_override_bulk_sigma():
    f = 1e6
    r = resistance(f, inner_conductor={"sigma": 20e6}, outer_conductor={"sigma": 40e6})[0]
    # inner Bessel term with 20 MS/m + outer Bessel term with 40 MS/m
    expected = r_inner(f, sigma=20e6) + r_outer_thick(f, sigma=40e6)
    assert r == pytest.approx(expected, rel=1e-3)


def test_magnetic_inner_conductor():
    f = 1e6
    r = resistance(f, inner_conductor={"sigma": 14.5e6, "mu_r": 20})[0]
    # inner: k = sqrt(j w mu0 20 sigma); outer stays bulk copper
    expected = r_inner(f, sigma=14.5e6, mu_r=20) + r_outer_thick(f)
    assert r == pytest.approx(expected, rel=1e-3)


def test_single_layer_list_equals_dict():
    layer = {"sigma": 20e6}
    assert resistance(1e8, inner_conductor=[layer])[0] == pytest.approx(
        resistance(1e8, inner_conductor=layer)[0], rel=1e-9
    )


def test_dc_current_is_carried_by_deepest_layer():
    stack = [
        {"sigma": 10e6, "boundary_loc": 0},
        {"sigma": 58e6, "boundary_loc": 1e-6},
    ]
    r = resistance(1.0, sigma=1e6, inner_conductor=stack, outer_conductor={"sigma": 58e6})[0]
    # copper bulk: 1/(58e6*pi*(0.5e-3)^2) = 0.021952 ohm/m
    expected = 1 / (58e6 * np.pi * A**2)
    assert r == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("which", ["inner_conductor", "outer_conductor"])
def test_roughness_increases_resistance(which):
    rough = resistance(10e9, **{which: {"sigma": SIGMA, "rms_roughness": 1e-6}})[0]
    # rough surface lengthens the current path, so R exceeds the smooth value
    assert rough > resistance(10e9)[0]

# NOT SETTLED: The 'tesche' model is only named, so only its dc and skin-effect limits are tested; which equivalent-circuit expression should set R in the transition region?
