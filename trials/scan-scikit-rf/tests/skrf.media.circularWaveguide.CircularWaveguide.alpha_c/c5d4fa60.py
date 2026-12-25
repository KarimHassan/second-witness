import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

C0 = 299792458.0              # m/s
MU0 = 4e-7 * np.pi            # H/m
ETA0 = MU0 * C0               # about 376.73 ohm
RHO_CU = 1.7e-8               # ohm*m

# Zeros of J_m' (TE) and of J_m (TM), standard tables
CHI_TE = {
    (0, 1): 3.831705970207512,
    (1, 1): 1.841183781340659,
    (2, 1): 3.054236928227140,
    (3, 1): 4.201188941210528,
    (1, 2): 5.331442773525033,
}
CHI_TM = {
    (0, 1): 2.404825557695773,
    (1, 1): 3.831705970207512,
    (2, 1): 5.135622301840683,
    (0, 2): 5.520078110286311,
}


def cutoff(chi, r, ep_r=1.0, mu_r=1.0):
    # fc = chi * c0 / (2 pi r sqrt(ep_r mu_r))
    return chi * C0 / (2 * np.pi * r * np.sqrt(ep_r * mu_r))


def expected_alpha(f, r, mode, m, n, rho, ep_r=1.0, mu_r=1.0):
    # Rs  = sqrt(pi f mu0 rho), walls are non-magnetic
    # eta = eta0 sqrt(mu_r / ep_r), filling material
    # TE: Rs / (r eta sqrt(1-(fc/f)^2)) * ((fc/f)^2 + m^2 / (chi'^2 - m^2))
    # TM: Rs / (r eta sqrt(1-(fc/f)^2))
    chi = (CHI_TE if mode == 'te' else CHI_TM)[(m, n)]
    x2 = (cutoff(chi, r, ep_r, mu_r) / f) ** 2
    rs = np.sqrt(np.pi * f * MU0 * rho)
    eta = ETA0 * np.sqrt(mu_r / ep_r)
    base = rs / (r * eta * np.sqrt(1 - x2))
    if mode == 'te':
        return base * (x2 + m**2 / (chi**2 - m**2))
    return base


def test_te11_numeric_anchor():
    freq = Frequency(10, 10, 1, unit='ghz')
    wg = CircularWaveguide(freq, r=0.01, mode_type='te', m=1, n=1, rho=RHO_CU)
    # Rs = sqrt(pi*1e10*4pi e-7*1.7e-8) = 0.025906
    # fc = 1.841184*c0/(2pi*0.01) = 8.7849 GHz, (fc/f)^2 = 0.771748
    # m^2/(chi^2-m^2) = 1/2.389958 = 0.418418
    # alpha = 0.025906/(0.01*376.730*0.477757)*(0.771748+0.418418) = 0.017130 Np/m
    np.testing.assert_allclose(wg.alpha_c, [0.017130], rtol=1e-3)


def test_tm01_numeric_anchor():
    freq = Frequency(15, 15, 1, unit='ghz')
    wg = CircularWaveguide(freq, r=0.01, mode_type='tm', m=0, n=1, rho=RHO_CU)
    # Rs = 0.025906*sqrt(1.5) = 0.031728
    # fc = 2.404826*c0/(2pi*0.01) = 11.4743 GHz, (fc/f)^2 = 0.585149
    # alpha = 0.031728/(0.01*376.730*0.644089) = 0.013076 Np/m
    np.testing.assert_allclose(wg.alpha_c, [0.013076], rtol=1e-3)


@pytest.mark.parametrize('m,n', sorted(CHI_TE))
def test_te_modes_over_band(m, n):
    r = 0.01
    fc = cutoff(CHI_TE[(m, n)], r)
    freq = Frequency(1.1 * fc, 3 * fc, 11, unit='hz')
    wg = CircularWaveguide(freq, r=r, mode_type='te', m=m, n=n, rho=RHO_CU)
    # TE formula in expected_alpha
    expected = expected_alpha(freq.f, r, 'te', m, n, RHO_CU)
    np.testing.assert_allclose(wg.alpha_c, expected, rtol=1e-6)


@pytest.mark.parametrize('m,n', sorted(CHI_TM))
def test_tm_modes_over_band(m, n):
    r = 0.01
    fc = cutoff(CHI_TM[(m, n)], r)
    freq = Frequency(1.1 * fc, 3 * fc, 11, unit='hz')
    wg = CircularWaveguide(freq, r=r, mode_type='tm', m=m, n=n, rho=RHO_CU)
    # TM formula in expected_alpha
    expected = expected_alpha(freq.f, r, 'tm', m, n, RHO_CU)
    np.testing.assert_allclose(wg.alpha_c, expected, rtol=1e-6)


@pytest.mark.parametrize('mode', ['te', 'tm'])
@pytest.mark.parametrize('ep_r,mu_r', [(2.1, 1.0), (1.0, 3.0), (4.0, 2.0)])
def test_filling_material(mode, ep_r, mu_r):
    r = 0.005
    chi = (CHI_TE if mode == 'te' else CHI_TM)[(1, 1)]
    fc = cutoff(chi, r, ep_r, mu_r)
    freq = Frequency(1.2 * fc, 2.5 * fc, 7, unit='hz')
    wg = CircularWaveguide(freq, r=r, mode_type=mode, m=1, n=1,
                           ep_r=ep_r, mu_r=mu_r, rho=RHO_CU)
    # eta = 376.73*sqrt(mu_r/ep_r); wall Rs keeps mu0 whatever mu_r is
    expected = expected_alpha(freq.f, r, mode, 1, 1, RHO_CU, ep_r, mu_r)
    np.testing.assert_allclose(wg.alpha_c, expected, rtol=1e-6)


@pytest.mark.parametrize('mode', ['te', 'tm'])
def test_zero_below_cutoff(mode):
    r = 0.01
    chi = (CHI_TE if mode == 'te' else CHI_TM)[(1, 1)]
    fc = cutoff(chi, r)
    freq = Frequency(0.2 * fc, 0.95 * fc, 6, unit='hz')
    wg = CircularWaveguide(freq, r=r, mode_type=mode, m=1, n=1, rho=RHO_CU)
    # below cutoff the loss is taken as 0
    np.testing.assert_array_equal(wg.alpha_c, np.zeros(6))


def test_band_straddling_cutoff():
    r = 0.01
    fc = cutoff(CHI_TE[(1, 1)], r)
    freq = Frequency(0.5 * fc, 2.0 * fc, 4, unit='hz')
    # points at 0.5, 1.0, 1.5, 2.0 times fc; the point at fc is not checked
    wg = CircularWaveguide(freq, r=r, mode_type='te', m=1, n=1, rho=RHO_CU)
    alpha = np.asarray(wg.alpha_c)
    # below cutoff: 0
    assert alpha[0] == 0
    # above cutoff: TE formula
    expected = expected_alpha(freq.f[2:], r, 'te', 1, 1, RHO_CU)
    np.testing.assert_allclose(alpha[2:], expected, rtol=1e-6)


def test_array_resistivity():
    r = 0.01
    freq = Frequency(10, 14, 3, unit='ghz')
    rho = np.array([1.7e-8, 2.8e-8, 7.0e-7])
    wg = CircularWaveguide(freq, r=r, mode_type='te', m=1, n=1, rho=rho)
    # each frequency point uses its own rho in Rs
    expected = expected_alpha(freq.f, r, 'te', 1, 1, rho)
    np.testing.assert_allclose(wg.alpha_c, expected, rtol=1e-6)


def test_scales_with_sqrt_resistivity():
    freq = Frequency(10, 14, 5, unit='ghz')
    a1 = CircularWaveguide(freq, r=0.01, rho=1e-8).alpha_c
    a4 = CircularWaveguide(freq, r=0.01, rho=4e-8).alpha_c
    # Rs ~ sqrt(rho), so sqrt(4) = 2
    np.testing.assert_allclose(a4, 2 * np.asarray(a1), rtol=1e-9)


def test_perfect_conductor_has_no_loss():
    freq = Frequency(88, 110, 101, unit='ghz')
    wg = CircularWaveguide(freq, r=0.5 * 2.39e-3)
    # no rho means a perfect electric conductor: Rs = 0, so alpha = 0
    assert np.all(np.asarray(wg.alpha_c) == 0)


# LOOKS WRONG: the `rho` property is documented as "conductivity of sidewalls in ohm*m", expected "resistivity", because ohm*m is the unit of resistivity and the class parameter calls it that.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky` for width and height, expected no such entries, because a circular cross-section has only the cut-off wave number `kc`.
# NOT SETTLED: for complex `ep_r` or `mu_r` (lossy filling), should `alpha_c` use the complex value, its real part or its magnitude in the wave impedance and cutoff frequency?
