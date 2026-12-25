import numpy as np
import pytest

from skrf.mathFunctions import ifft

# The position of zero time and the expected ordering of the input are not
# documented, so these tests hold for any circular shift of input or output.


def tone(n_points, delay):
    """Frequency response of a pure delay of `delay` time samples."""
    k = np.arange(n_points)
    return np.exp(-2j * np.pi * k * delay / n_points)


@pytest.mark.parametrize("n_points", [8, 9])
def test_constant_spectrum_gives_single_unit_impulse(n_points):
    result = ifft(np.ones(n_points, dtype=complex))

    # one sample: (1/N) * sum of N ones = N/N = 1; other N-1 samples: 0
    expected = np.zeros(n_points)
    expected[-1] = 1.0
    np.testing.assert_allclose(np.sort(np.abs(result)), expected, atol=1e-12)


@pytest.mark.parametrize("n_points", [8, 9])
def test_single_frequency_sample_gives_flat_magnitude(n_points):
    x = np.zeros(n_points, dtype=complex)
    x[2] = 3 - 4j

    result = ifft(x)

    # every sample: |3 - 4j| / N = 5 / N
    np.testing.assert_allclose(np.abs(result), np.full(n_points, 5 / n_points), atol=1e-12)


@pytest.mark.parametrize("n_points", [8, 9])
def test_pure_delay_gives_single_impulse(n_points):
    result = ifft(0.5 * tone(n_points, 3))

    # one sample: 0.5 * N / N = 0.5; other N-1 samples: 0
    expected = np.zeros(n_points)
    expected[-1] = 0.5
    np.testing.assert_allclose(np.sort(np.abs(result)), expected, atol=1e-12)


@pytest.mark.parametrize("n_points", [8, 9])
def test_longer_delay_appears_later_in_time(n_points):
    peak_1 = np.argmax(np.abs(ifft(tone(n_points, 1))))
    peak_3 = np.argmax(np.abs(ifft(tone(n_points, 3))))

    # inverse transform: peak moves by 3 - 1 = +2 samples (circularly)
    assert (peak_3 - peak_1) % n_points == 2


def test_two_reflections_keep_amplitudes_and_spacing():
    x = 1.0 * tone(16, 2) + 0.25 * tone(16, 7)

    magnitude = np.abs(ifft(x))
    order = np.argsort(magnitude)
    strong, weak = order[-1], order[-2]

    # amplitudes are 1.0 and 0.25; spacing is 7 - 2 = 5 samples
    np.testing.assert_allclose(magnitude[[strong, weak]], [1.0, 0.25], atol=1e-12)
    np.testing.assert_allclose(magnitude[order[:-2]], 0, atol=1e-12)
    assert (weak - strong) % 16 == 5


def test_energy_follows_parseval():
    x = np.array([1, 2j, -3, 4 - 1j, 0.5])

    result = ifft(x)

    # sum |x|^2 = 1 + 4 + 9 + 17 + 0.25 = 31.25; divided by N = 5 gives 6.25
    np.testing.assert_allclose(np.sum(np.abs(result) ** 2), 6.25)


def test_transform_is_linear():
    a = np.array([1, 2j, -3, 4 - 1j, 0.5, -2j])
    b = np.array([0.5j, -1, 2, 3, -4j, 1 + 1j])

    combined = ifft(2 * a - 3j * b)

    # linearity: F(2a - 3jb) = 2 F(a) - 3j F(b)
    np.testing.assert_allclose(combined, 2 * ifft(a) - 3j * ifft(b), atol=1e-12)


def test_accepts_array_like_list():
    result = ifft([2, 2, 2, 2])

    # one sample: (2 + 2 + 2 + 2) / 4 = 2; other samples: 0
    np.testing.assert_allclose(np.sort(np.abs(result)), [0, 0, 0, 2], atol=1e-12)


def test_output_shape_matches_input():
    x = np.arange(7) + 1j

    # N = 7 frequency points give 7 time samples
    assert ifft(x).shape == (7,)


def test_input_is_not_modified():
    x = np.array([1, 2j, -3, 4 - 1j, 0.5])
    original = x.copy()

    ifft(x)

    np.testing.assert_array_equal(x, original)


# NOT SETTLED: the docs do not say where zero frequency or the band centre sits in the input, or zero time in the output; should the function apply ifftshift to the input, fftshift to the output, both or neither?
# NOT SETTLED: the docs do not name the frequency axis of a multidimensional input; for S-parameters shaped (nfreq, nports, nports), is the transform taken along axis 0?
