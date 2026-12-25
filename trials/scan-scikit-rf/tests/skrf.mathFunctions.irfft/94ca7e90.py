import numpy as np
import pytest

from skrf.mathFunctions import irfft


def assert_time_signal(result, expected):
    """
    Compare with the expected signal, given with t=0 at index 0.

    The documentation does not say where t=0 sits in the output, so both the
    native FFT order and the centred (fftshift) order are accepted.
    """
    result = np.asarray(result)
    expected = np.asarray(expected, dtype=float)
    assert result.shape == expected.shape
    assert np.isrealobj(result)
    native = np.allclose(result, expected, rtol=0, atol=1e-12)
    centred = np.allclose(result, np.fft.fftshift(expected), rtol=0, atol=1e-12)
    assert native or centred, f"got {result}, expected {expected} (native or centred)"


def test_dc_only_gives_constant():
    x = np.array([4, 0, 0], dtype=complex)
    # n = 2*(3-1) = 4; y[t] = X0/n = 4/4 = 1
    assert_time_signal(irfft(x), [1, 1, 1, 1])


def test_positive_frequency_is_mirrored_into_cosine():
    x = np.array([0, 2, 0], dtype=complex)
    # full spectrum [0, 2, 0, 2]; y[t] = (2*j^t + 2*(-j)^t)/4 = cos(pi*t/2)
    assert_time_signal(irfft(x), [1, 0, -1, 0])


def test_negative_frequency_uses_complex_conjugate():
    x = np.array([0, -2j, 0])
    # full spectrum [0, -2j, 0, +2j]; y[t] = (-2j*j^t + 2j*(-j)^t)/4 = sin(pi*t/2)
    assert_time_signal(irfft(x), [0, 1, 0, -1])


def test_highest_bin_is_counted_once_for_even_length():
    x = np.array([0, 0, 4], dtype=complex)
    # full spectrum [0, 0, 4, 0]; y[t] = 4*(-1)^t/4 = (-1)^t
    assert_time_signal(irfft(x), [1, -1, 1, -1])


def test_flat_spectrum_gives_impulse():
    x = np.ones(3, dtype=complex)
    # full spectrum [1, 1, 1, 1]; y[0] = 4/4 = 1, all other samples sum to 0
    assert_time_signal(irfft(x), [1, 0, 0, 0])


def test_linear_phase_gives_delayed_impulse():
    x = np.array([1, -1j, -1])
    # X[k] = exp(-2j*pi*k*1/4), k = 0, 1, 2; this is a delay of one sample
    assert_time_signal(irfft(x), [0, 1, 0, 0])


def test_real_valued_input_is_accepted():
    x = np.array([4.0, 0.0, 0.0])
    # y[t] = 4/4 = 1
    assert_time_signal(irfft(x), [1, 1, 1, 1])


@pytest.mark.parametrize("m", [2, 5, 16])
def test_default_output_length(m):
    x = np.ones(m, dtype=complex)
    # numpy.fft.irfft with n=None returns 2*(m-1) samples
    assert np.asarray(irfft(x)).shape == (2 * (m - 1),)


def test_odd_n_dc():
    x = np.array([5, 0, 0], dtype=complex)
    # n = 5; y[t] = 5/5 = 1
    assert_time_signal(irfft(x, n=5), np.ones(5))


def test_odd_n_cosine():
    x = np.array([0, 2.5, 0], dtype=complex)
    t = np.arange(5)
    # y[t] = 2*Re(2.5*exp(2j*pi*t/5))/5 = cos(2*pi*t/5)
    assert_time_signal(irfft(x, n=5), np.cos(2 * np.pi * t / 5))


def test_larger_n_zero_pads_spectrum():
    x = np.array([0, 4], dtype=complex)
    t = np.arange(8)
    # n = 8 needs 5 bins: [0, 4, 0, 0, 0]; y[t] = 2*4*cos(2*pi*t/8)/8
    assert_time_signal(irfft(x, n=8), np.cos(np.pi * t / 4))


def test_smaller_n_truncates_spectrum():
    x = np.array([4, 0, 0, 9, 9], dtype=complex)
    # n = 4 uses 4//2 + 1 = 3 bins: [4, 0, 0]; y[t] = 4/4 = 1
    assert_time_signal(irfft(x, n=4), [1, 1, 1, 1])


@pytest.mark.parametrize("length", [8, 9, 64, 65])
def test_recovers_real_signal_from_nonnegative_frequencies(length):
    signal = np.random.default_rng(0).standard_normal(length)
    spectrum = np.fft.rfft(signal)
    # the conjugate-symmetric inverse of rfft(signal) is signal itself
    assert_time_signal(irfft(spectrum, n=length), signal)


# NOT SETTLED: where t=0 sits in the output is not stated; should it be at index 0, as in numpy.fft.irfft, or centred with fftshift?
# NOT SETTLED: the transform axis for multidimensional S-parameter arrays is not stated; is frequency the first axis, or the last as in numpy's default?
