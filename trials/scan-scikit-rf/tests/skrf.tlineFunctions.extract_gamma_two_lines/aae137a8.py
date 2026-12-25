import numpy as np
import pytest
import skrf as rf
from skrf.media import DefinedGammaZ0
from skrf.network import Network
from skrf.tlineFunctions import extract_gamma_two_lines


def make_freq(start=1, stop=10, npoints=10):
    return rf.Frequency(start, stop, npoints, "GHz")


def abcd_matrix(a, b, c, d, n):
    m = np.empty((n, 2, 2), dtype=complex)
    m[:, 0, 0] = a
    m[:, 0, 1] = b
    m[:, 1, 0] = c
    m[:, 1, 1] = d
    return m


def line_abcd(gamma, length, zc):
    gl = gamma * length
    return abcd_matrix(np.cosh(gl), zc * np.sinh(gl),
                       np.sinh(gl) / zc, np.cosh(gl), len(gamma))


def transitions(freq):
    """Two different, asymmetric, lossy transitions."""
    w = 2 * np.pi * freq.f
    n = len(w)
    series = abcd_matrix(1, 3 + 1j * w * 0.2e-9, 0, 1, n)
    shunt = abcd_matrix(1, 0, 0.002 + 1j * w * 0.15e-12, 1, n)
    left = series @ shunt
    right = shunt @ shunt @ series
    return left, right


def to_network(freq, abcd, z1=50, z2=50, **kwargs):
    """ABCD to S (traveling waves), port impedances z1 and z2."""
    a, b = abcd[:, 0, 0], abcd[:, 0, 1]
    c, d = abcd[:, 1, 0], abcd[:, 1, 1]
    den = a * z2 + b + c * z1 * z2 + d * z1
    root = np.sqrt(z1 + 0j) * np.sqrt(z2 + 0j)
    s = np.empty_like(abcd)
    s[:, 0, 0] = (a * z2 + b - c * z1 * z2 - d * z1) / den
    s[:, 0, 1] = 2 * (a * d - b * c) * root / den
    s[:, 1, 0] = 2 * root / den
    s[:, 1, 1] = (-a * z2 + b - c * z1 * z2 + d * z1) / den
    z0 = np.tile(np.array([z1, z2]), (len(freq.f), 1))
    return Network(frequency=freq, s=s, z0=z0, **kwargs)


def make_pair(freq, gamma, l_short=5e-3, delta=3e-3, zc=42, z1=50, z2=50,
              **kwargs):
    left, right = transitions(freq)
    short = left @ line_abcd(gamma, l_short, zc) @ right
    long = left @ line_abcd(gamma, l_short + delta, zc) @ right
    return (to_network(freq, short, z1, z2, **kwargs),
            to_network(freq, long, z1, z2, **kwargs))


def lossy_gamma(freq, v=1.5e8, alpha=20):
    # gamma = alpha + j*2*pi*f/v
    return alpha + 1j * 2 * np.pi * freq.f / v


def test_docstring_example():
    freq = make_freq()
    # gamma = 20 + j*2*pi*f/1.5e8
    gamma = lossy_gamma(freq)
    media = DefinedGammaZ0(freq, z0=50, gamma=gamma, z0_port=50)
    bump = media.shunt_capacitor(0.1e-12)
    short = bump ** media.line(5, "mm") ** bump.flipped()
    long = bump ** media.line(8, "mm") ** bump.flipped()
    result = extract_gamma_two_lines(short, long, delta_length=3e-3)
    np.testing.assert_allclose(result, gamma, rtol=1e-7)


def test_returns_complex_array_of_shape_nfreq():
    freq = make_freq(npoints=17)
    short, long = make_pair(freq, lossy_gamma(freq))
    result = extract_gamma_two_lines(short, long, 3e-3)
    assert isinstance(result, np.ndarray)
    assert result.shape == (17,)  # one value per frequency
    assert np.iscomplexobj(result)


def test_asymmetric_transitions_are_removed():
    freq = make_freq()
    # gamma = 20 + j*2*pi*f/1.5e8
    gamma = lossy_gamma(freq)
    short, long = make_pair(freq, gamma)
    result = extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_allclose(result, gamma, rtol=1e-7)


@pytest.mark.parametrize("l_short", [0.0, 1e-3, 12e-3, 31e-3])
def test_result_independent_of_short_line_length(l_short):
    freq = make_freq()
    gamma = lossy_gamma(freq)  # 20 + j*2*pi*f/1.5e8
    short, long = make_pair(freq, gamma, l_short=l_short)
    result = extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_allclose(result, gamma, rtol=1e-7)


def test_frequency_dependent_loss_and_dispersion():
    freq = make_freq(npoints=31)
    # alpha = 3*sqrt(f/1 GHz); beta = 2*pi*f*sqrt(eps)/c,
    # eps = 4 + 0.2*f/10 GHz
    alpha = 3 * np.sqrt(freq.f / 1e9)
    beta = 2 * np.pi * freq.f * np.sqrt(4 + 0.2 * freq.f / 1e10) / 299792458
    gamma = alpha + 1j * beta
    short, long = make_pair(freq, gamma)
    result = extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_allclose(result, gamma, rtol=1e-7)


def test_phase_is_unwrapped_over_several_half_waves():
    freq = make_freq(1, 10, 37)
    # beta*dl at 1 GHz = 2*pi*1e9/2e8*0.05 = 1.571 < pi
    # step = 0.25 GHz -> 0.393 rad; at 10 GHz beta*dl = 15.71 rad
    gamma = lossy_gamma(freq, v=2e8, alpha=5)
    short, long = make_pair(freq, gamma, delta=0.05)
    result = extract_gamma_two_lines(short, long, 0.05)
    np.testing.assert_allclose(result, gamma, rtol=1e-6)


def test_lossless_line_below_half_wave_takes_positive_phase():
    freq = make_freq()
    # gamma = j*2*pi*f/1.5e8; beta*dl max = 418.9*3e-3 = 1.257 < pi
    gamma = 1j * 2 * np.pi * freq.f / 1.5e8
    short, long = make_pair(freq, gamma)
    result = extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_allclose(result.imag, gamma.imag, rtol=1e-7)
    np.testing.assert_allclose(result.real, 0, atol=1e-6)


def test_delta_length_scales_the_result():
    freq = make_freq()
    gamma = lossy_gamma(freq)
    short, long = make_pair(freq, gamma)
    result = extract_gamma_two_lines(short, long, 6e-3)
    # eigenvalue exp(gamma*3e-3) divided by 6e-3 m gives gamma*3/6
    np.testing.assert_allclose(result, gamma * 0.5, rtol=1e-7)


@pytest.mark.parametrize("z1, z2", [(75, 75), (50, 75), (20, 110)])
def test_real_and_unequal_port_impedances(z1, z2):
    freq = make_freq()
    gamma = lossy_gamma(freq)  # 20 + j*2*pi*f/1.5e8
    short, long = make_pair(freq, gamma, z1=z1, z2=z2)
    result = extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_allclose(result, gamma, rtol=1e-7)


def test_complex_port_impedances():
    freq = make_freq()
    gamma = lossy_gamma(freq)  # 20 + j*2*pi*f/1.5e8
    short, long = make_pair(freq, gamma, z1=50 + 10j, z2=65 - 8j,
                            s_def="traveling")
    result = extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_allclose(result, gamma, rtol=1e-7)


def test_inputs_are_not_modified():
    freq = make_freq()
    short, long = make_pair(freq, lossy_gamma(freq))
    s_short, s_long = short.s.copy(), long.s.copy()
    extract_gamma_two_lines(short, long, 3e-3)
    np.testing.assert_array_equal(short.s, s_short)
    np.testing.assert_array_equal(long.s, s_long)


@pytest.mark.parametrize("delta", [0.0, -3e-3])
def test_non_positive_delta_length_raises(delta):
    freq = make_freq()
    short, long = make_pair(freq, lossy_gamma(freq))
    with pytest.raises(ValueError):
        extract_gamma_two_lines(short, long, delta)


@pytest.mark.parametrize("nports", [1, 3])
@pytest.mark.parametrize("position", ["short", "long"])
def test_non_two_port_raises(nports, position):
    freq = make_freq()
    short, long = make_pair(freq, lossy_gamma(freq))
    bad = Network(frequency=freq,
                  s=np.full((10, nports, nports), 0.1 + 0j), z0=50)
    args = (bad, long) if position == "short" else (short, bad)
    with pytest.raises(ValueError):
        extract_gamma_two_lines(*args, 3e-3)


@pytest.mark.parametrize("other", [(1, 10, 11), (2, 11, 10)])
def test_different_frequency_axes_raise(other):
    freq_a = make_freq()
    freq_b = make_freq(*other)
    short, _ = make_pair(freq_a, lossy_gamma(freq_a))
    _, long = make_pair(freq_b, lossy_gamma(freq_b))
    with pytest.raises(ValueError):
        extract_gamma_two_lines(short, long, 3e-3)
