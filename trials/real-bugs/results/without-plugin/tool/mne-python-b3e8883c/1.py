import numpy as np
import pytest

from mne.time_frequency.multitaper import psd_array_multitaper

SFREQ = 200.0


def _noise(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def _psd(x, sfreq=SFREQ, **kwargs):
    kwargs.setdefault("verbose", False)
    return psd_array_multitaper(x, sfreq, **kwargs)


def _segments_last(psds, n_segments):
    axes = [i for i, size in enumerate(psds.shape) if size == n_segments]
    assert len(axes) == 1
    return np.moveaxis(psds, axes[0], -1)


@pytest.mark.parametrize("shape", [(400,), (3, 400), (2, 3, 400)])
def test_shape_and_frequencies(shape):
    psds, freqs = _psd(_noise(shape))
    # n_freqs = 400 / 2 + 1 = 201; spacing = 200 / 400 = 0.5 Hz
    assert psds.shape == shape[:-1] + (201,)
    np.testing.assert_allclose(freqs, np.arange(201) * 0.5)
    assert np.isrealobj(psds)
    assert np.all(psds >= 0)


def test_fmin_fmax_select_frequencies():
    x = _noise((2, 400))
    full, all_freqs = _psd(x)
    psds, freqs = _psd(x, fmin=10.2, fmax=30.2)
    # bins 10.5, 11.0, ..., 30.0: (30 - 10.5) / 0.5 + 1 = 40
    np.testing.assert_allclose(freqs, 10.5 + 0.5 * np.arange(40))
    mask = (all_freqs >= 10.2) & (all_freqs <= 30.2)
    np.testing.assert_allclose(psds, full[:, mask])


def test_default_bandwidth():
    x = _noise((2, 400))
    default, _ = _psd(x)
    # 8 * sfreq / n_times = 8 * 200 / 400 = 4 Hz
    explicit, _ = _psd(x, bandwidth=4.0)
    np.testing.assert_allclose(default, explicit)


def test_sinusoid_power_is_concentrated_within_bandwidth():
    t = np.arange(400) / SFREQ
    x = np.sin(2 * np.pi * 20.0 * t)
    psds, freqs = _psd(x, bandwidth=4.0)
    # smoothing covers 20 +/- 4 / 2 = 18 to 22 Hz
    inside = (freqs >= 18.0) & (freqs <= 22.0)
    # low_bias tapers each have more than 90% concentration in the band
    assert psds[inside].sum() / psds.sum() > 0.9
    assert 18.0 <= freqs[np.argmax(psds)] <= 22.0


def test_full_normalization_integrates_to_signal_power():
    t = np.arange(400) / SFREQ
    x = 3.0 * np.sin(2 * np.pi * 20.0 * t)
    psds, freqs = _psd(x, bandwidth=4.0, normalization="full")
    # mean square = 3**2 / 2 = 4.5; a density integrates to this
    assert np.sum(psds) * (freqs[1] - freqs[0]) == pytest.approx(4.5, rel=0.02)


def test_full_normalization_divides_by_sfreq():
    x = _noise((2, 400))
    length, _ = _psd(x, normalization="length")
    full, _ = _psd(x, normalization="full")
    # "full" additionally divides by sfreq = 200
    np.testing.assert_allclose(full, length / 200.0)


def test_default_normalization_is_length():
    x = _noise(400)
    np.testing.assert_allclose(_psd(x)[0], _psd(x, normalization="length")[0])


def test_power_scales_quadratically():
    x = _noise((2, 400))
    # amplitude * 3 gives power * 3**2 = 9
    np.testing.assert_allclose(_psd(3.0 * x)[0], 9.0 * _psd(x)[0])


def test_channels_are_independent():
    x = _noise((3, 400))
    psds, _ = _psd(x)
    for idx in range(3):
        np.testing.assert_allclose(psds[idx], _psd(x[idx])[0])


def test_input_is_not_modified():
    x = _noise((2, 400)) + 5.0
    original = x.copy()
    _psd(x)
    np.testing.assert_array_equal(x, original)


def test_remove_dc_ignores_offset():
    x = _noise((2, 400))
    np.testing.assert_allclose(_psd(x + 50.0)[0], _psd(x)[0], atol=1e-8)


def test_remove_dc_false_keeps_offset():
    x = _noise(400) + 50.0
    kept, _ = _psd(x, remove_dc=False)
    removed, _ = _psd(x, remove_dc=True)
    assert kept[0] > 100 * removed[0]


def test_remove_dc_is_applied_per_segment():
    x = _noise((2, 400))
    offsets = np.repeat([5.0, -20.0, 40.0, 1.0], 100)
    kwargs = dict(n_per_seg=100, bandwidth=8.0)
    np.testing.assert_allclose(
        _psd(x + offsets, **kwargs)[0], _psd(x, **kwargs)[0], atol=1e-8
    )


@pytest.mark.parametrize(
    "n_overlap, starts",
    [
        # (400 - 100) / 100 + 1 = 4 segments
        (0, [0, 100, 200, 300]),
        # (400 - 100) / 50 + 1 = 7 segments
        (50, [0, 50, 100, 150, 200, 250, 300]),
    ],
)
def test_unaggregated_segments(n_overlap, starts):
    x = _noise((2, 400))
    psds, freqs = _psd(
        x, n_per_seg=100, n_overlap=n_overlap, bandwidth=8.0, average=None
    )
    # 100 / 2 + 1 = 51 frequencies, spacing 200 / 100 = 2 Hz
    np.testing.assert_allclose(freqs, np.arange(51) * 2.0)
    assert psds.ndim == 3
    psds = _segments_last(psds, len(starts))
    assert psds.shape == (2, 51, len(starts))
    for idx, start in enumerate(starts):
        expected, _ = _psd(x[:, start : start + 100], bandwidth=8.0)
        np.testing.assert_allclose(psds[..., idx], expected)


def test_mean_average_over_segments():
    x = _noise((2, 400))
    kwargs = dict(n_per_seg=100, bandwidth=8.0)
    segments = _segments_last(_psd(x, average=None, **kwargs)[0], 4)
    mean, _ = _psd(x, average="mean", **kwargs)
    assert mean.shape == (2, 51)
    np.testing.assert_allclose(mean, segments.mean(axis=-1))


def test_median_average_is_bias_corrected():
    x = _noise((2, 500))
    kwargs = dict(n_per_seg=100, bandwidth=8.0)
    # 500 / 100 = 5 segments
    segments = _segments_last(_psd(x, average=None, **kwargs)[0], 5)
    median, _ = _psd(x, average="median", **kwargs)
    ratio = median / np.median(segments, axis=-1)
    # one bias factor for 5 segments; the median of power underestimates the mean
    np.testing.assert_allclose(ratio, ratio.flat[0])
    assert ratio.flat[0] > 1.0


@pytest.mark.parametrize("n_overlap", [100, 150])
def test_too_large_overlap_is_adjusted(n_overlap):
    psds, freqs = _psd(
        _noise((2, 400)), n_per_seg=100, n_overlap=n_overlap, bandwidth=8.0
    )
    assert psds.shape == (2, 51)
    assert freqs.shape == (51,)
    assert np.all(np.isfinite(psds))


def test_complex_output():
    x = _noise((2, 400))
    out = _psd(x, output="complex", average=None, bandwidth=4.0)
    assert len(out) == 3
    coefs, freqs, weights = out
    assert np.iscomplexobj(coefs)
    # a length-one segment axis may be present without segmentation
    coefs = np.squeeze(coefs)
    assert coefs.ndim == 3
    assert coefs.shape[0] == 2
    assert coefs.shape[2] == 201
    assert freqs.shape == (201,)
    assert coefs.shape[1] in np.shape(weights)

    doubled = np.squeeze(
        _psd(2.0 * x, output="complex", average=None, bandwidth=4.0)[0]
    )
    # Fourier coefficients are linear in the data: factor 2
    np.testing.assert_allclose(doubled, 2.0 * coefs, atol=1e-10)


def test_low_bias_does_not_add_tapers():
    x = _noise((2, 400))
    kwargs = dict(output="complex", average=None, bandwidth=4.0)
    low = np.squeeze(_psd(x, low_bias=True, **kwargs)[0])
    every = np.squeeze(_psd(x, low_bias=False, **kwargs)[0])
    assert low.shape[1] <= every.shape[1]


def test_adaptive_finds_sinusoid():
    t = np.arange(400) / SFREQ
    x = np.sin(2 * np.pi * 20.0 * t) + 0.1 * _noise((2, 400))
    psds, freqs = _psd(x, adaptive=True, bandwidth=4.0)
    assert psds.shape == (2, 201)
    assert np.all(psds >= 0)
    # peak must lie within 20 +/- 4 / 2 Hz
    assert np.all(np.abs(freqs[np.argmax(psds, axis=-1)] - 20.0) <= 2.0)


def test_n_jobs_none_is_sequential():
    x = _noise((2, 400))
    np.testing.assert_allclose(_psd(x, n_jobs=None)[0], _psd(x, n_jobs=1)[0])


def test_return_generator():
    x = _noise((3, 2, 400))
    expected, expected_freqs = _psd(x)
    generator, freqs = _psd(x, return_generator=True)
    assert iter(generator) is generator
    items = list(generator)
    # one item per entry of the first dimension: 3
    assert len(items) == 3
    np.testing.assert_allclose(np.stack(items), expected)
    np.testing.assert_allclose(freqs, expected_freqs)


def test_return_generator_has_no_effect_for_1d():
    x = _noise(400)
    psds, _ = _psd(x, return_generator=True)
    assert isinstance(psds, np.ndarray)
    np.testing.assert_allclose(psds, _psd(x)[0])


# LOOKS WRONG: `average` must be None when output="complex", yet it defaults to "mean" and Returns gives a complex shape for "mean"; I would expect one consistent rule, since output="complex" alone would break the stated requirement.
# LOOKS WRONG: the default normalization="length" is returned as a "power spectral density", but I would expect a density to be divided by sfreq (units of signal**2/Hz), as only "full" does.

# NOT SETTLED: with n_per_seg set, is the default bandwidth 8 * sfreq / n_times computed from the whole signal length or from the segment length?
# NOT SETTLED: where is the segment axis when average=None, before or after the frequency (and taper) axes?
