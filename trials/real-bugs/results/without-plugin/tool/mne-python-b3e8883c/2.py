import numpy as np
import pytest

from mne.time_frequency.multitaper import psd_array_multitaper

SFREQ = 500.0


def _noise(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def _psd(x, sfreq=SFREQ, **kwargs):
    kwargs.setdefault("verbose", False)
    return psd_array_multitaper(x, sfreq, **kwargs)


@pytest.mark.parametrize("shape", [(1000,), (3, 1000), (2, 3, 1000)])
def test_output_shape_and_frequencies(shape):
    psds, freqs = _psd(_noise(shape))
    # n=1000, sfreq=500: spacing 500/1000 = 0.5 Hz, 0..250 Hz -> 501 bins
    assert psds.shape == shape[:-1] + (501,)
    np.testing.assert_allclose(freqs, np.arange(501) * 0.5)
    assert np.isrealobj(psds)
    assert np.all(np.isfinite(psds))
    assert np.all(psds >= 0)


def test_frequencies_for_odd_length():
    psds, freqs = _psd(_noise(101), sfreq=101.0)
    # spacing 101/101 = 1 Hz; highest bin not above 101/2 = 50.5 is 50 -> 51 bins
    np.testing.assert_allclose(freqs, np.arange(51))
    assert psds.shape == (51,)


def test_fmin_fmax_select_frequencies():
    x = _noise((2, 1000))
    full, all_freqs = _psd(x)
    psds, freqs = _psd(x, fmin=10.2, fmax=20.3)
    # 0.5 Hz grid inside [10.2, 20.3]: 10.5..20.0 -> (20 - 10.5)/0.5 + 1 = 20 bins
    np.testing.assert_allclose(freqs, np.arange(21, 41) * 0.5)
    mask = (all_freqs >= 10.2) & (all_freqs <= 20.3)
    np.testing.assert_allclose(psds, full[:, mask])


def test_default_bandwidth():
    x = _noise((2, 1000))
    default, _ = _psd(x)
    # 8 * sfreq / n_times = 8 * 500 / 1000 = 4 Hz
    explicit, _ = _psd(x, bandwidth=4.0)
    np.testing.assert_allclose(default, explicit)


def test_sinusoid_power_is_concentrated_within_bandwidth():
    t = np.arange(1000) / SFREQ
    psds, freqs = _psd(np.sin(2 * np.pi * 50 * t), bandwidth=4.0)
    # half bandwidth = 2 Hz, plus one 0.5 Hz bin of margin -> 47.5..52.5 Hz
    band = np.abs(freqs - 50) <= 2.5
    # low-bias tapers each have more than 90% concentration within the band
    assert psds[band].sum() / psds.sum() > 0.9


@pytest.mark.parametrize("adaptive", [False, True])
def test_power_scales_with_amplitude_squared(adaptive):
    x = _noise((2, 500))
    one, _ = _psd(x, adaptive=adaptive)
    three, _ = _psd(3 * x, adaptive=adaptive)
    # power is quadratic in amplitude: 3**2 = 9
    np.testing.assert_allclose(three, 9 * one, rtol=1e-5)


def test_full_normalization_divides_by_sampling_rate():
    x = _noise((2, 1000))
    length, _ = _psd(x, normalization="length")
    full, _ = _psd(x, normalization="full")
    # "full" adds the sampling-rate normalization: length / 500
    np.testing.assert_allclose(full, length / 500.0)


def test_default_normalization_is_length():
    x = _noise(500)
    default, _ = _psd(x)
    length, _ = _psd(x, normalization="length")
    np.testing.assert_allclose(default, length)


def test_remove_dc_ignores_offset():
    x = _noise((2, 1000))
    base, _ = _psd(x, remove_dc=True)
    shifted, _ = _psd(x + 100.0, remove_dc=True)
    np.testing.assert_allclose(shifted, base, rtol=1e-6)


def test_keeping_dc_retains_offset():
    x = _noise(1000) + 100.0
    removed, _ = _psd(x, remove_dc=True)
    kept, _ = _psd(x, remove_dc=False)
    # offset 100 is far larger than the unit-variance noise at 0 Hz
    assert kept[0] > 100 * removed[0]


def test_channels_are_independent():
    x = _noise((3, 500))
    together, _ = _psd(x)
    for ii in range(3):
        alone, _ = _psd(x[ii])
        np.testing.assert_allclose(together[ii], alone)


def test_complex_output_shape_and_linearity():
    x = _noise(100)
    coefs, freqs, weights = _psd(x, sfreq=100.0, output="complex", average=None)
    double, _, _ = _psd(2 * x, sfreq=100.0, output="complex", average=None)
    # spacing 100/100 = 1 Hz, 0..50 Hz -> 51 bins
    np.testing.assert_allclose(freqs, np.arange(51))
    assert np.iscomplexobj(coefs)
    squeezed = np.squeeze(coefs)
    assert squeezed.ndim == 2  # tapers and frequencies
    assert 51 in squeezed.shape
    n_tapers = squeezed.size // 51
    assert np.asarray(weights).size == n_tapers
    # Fourier coefficients are linear in the data
    np.testing.assert_allclose(double, 2 * coefs)


def test_low_bias_does_not_add_tapers():
    x = _noise(100)
    kwargs = dict(sfreq=100.0, output="complex", average=None)
    low, _, _ = _psd(x, low_bias=True, **kwargs)
    all_, _, _ = _psd(x, low_bias=False, **kwargs)
    # low_bias only filters tapers, so it can never keep more of them
    assert low.size <= all_.size


def test_average_none_without_segmentation_adds_segment_axis():
    x = _noise((2, 500))
    psds, freqs = _psd(x, average=None)
    mean, _ = _psd(x)
    # one segment (the whole signal): input ndim + frequency + segment = 2 + 2 - 1
    assert psds.ndim == 3
    assert sorted(psds.shape) == sorted((2, len(freqs), 1))
    np.testing.assert_allclose(np.squeeze(psds), mean)


@pytest.mark.parametrize(
    "n_overlap, n_segments",
    [
        (0, 4),  # (1000 - 250) // 250 + 1 = 4
        (125, 7),  # (1000 - 250) // (250 - 125) + 1 = 7
    ],
)
def test_segments_match_separate_computation(n_overlap, n_segments):
    x = _noise((2, 1000))
    kwargs = dict(bandwidth=16.0, n_per_seg=250, n_overlap=n_overlap)
    segs, freqs = _psd(x, average=None, **kwargs)
    mean, _ = _psd(x, average="mean", **kwargs)
    # segment length 250: spacing 500/250 = 2 Hz, 0..250 Hz -> 126 bins
    np.testing.assert_allclose(freqs, np.arange(126) * 2.0)
    assert sorted(segs.shape) == sorted((2, 126, n_segments))
    segs = np.moveaxis(segs, segs.shape.index(n_segments), -1)
    step = 250 - n_overlap
    for ii in range(n_segments):
        alone, _ = _psd(x[:, ii * step : ii * step + 250], bandwidth=16.0)
        np.testing.assert_allclose(segs[..., ii], alone)
    np.testing.assert_allclose(mean, segs.mean(-1))


def test_median_is_bias_corrected_median_of_segments():
    x = _noise((2, 1000))
    kwargs = dict(bandwidth=16.0, n_per_seg=250)
    segs, _ = _psd(x, average=None, **kwargs)
    median, _ = _psd(x, average="median", **kwargs)
    segs = np.moveaxis(segs, segs.shape.index(4), -1)
    ratio = median / np.median(segs, axis=-1)
    # the bias correction depends on the segment count, so it is one constant
    np.testing.assert_allclose(ratio, ratio.flat[0])
    assert not np.isclose(ratio.flat[0], 1.0)


def test_return_generator_yields_each_item():
    x = _noise((3, 500))
    expected, freqs = _psd(x)
    gen, gen_freqs = _psd(x, return_generator=True)
    assert iter(gen) is gen
    items = list(gen)
    assert len(items) == 3
    np.testing.assert_allclose(np.stack(items), expected)
    np.testing.assert_allclose(gen_freqs, freqs)


def test_return_generator_has_no_effect_on_1d():
    x = _noise(500)
    expected, _ = _psd(x)
    psds, _ = _psd(x, return_generator=True)
    assert isinstance(psds, np.ndarray)
    np.testing.assert_allclose(psds, expected)


# LOOKS WRONG: `average` "Must be None when output='complex'" but defaults to 'mean', so I would expect the docs to say complex output overrides or ignores the default, since `output='complex'` alone would otherwise be invalid.

# NOT SETTLED: the default bandwidth with `n_per_seg` set could be 8 * sfreq / n_times or 8 * sfreq / n_per_seg; which length is meant?
# NOT SETTLED: the absolute PSD scaling is not defined; is the spectrum one-sided with power doubled, and if so are the DC and Nyquist bins excluded from doubling?
