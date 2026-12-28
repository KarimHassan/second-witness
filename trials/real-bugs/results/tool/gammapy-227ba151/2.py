import numpy as np
import pytest

from gammapy.datasets import SpectrumDatasetOnOff
from gammapy.maps import MapAxis, RegionGeom, RegionNDMap
from gammapy.stats.fit_statistics import WStatFitStatistic

N_ON = [12, 7, 30, 4]
N_OFF = [20, 25, 18, 9]


def make_dataset(n_on, n_off, mask_safe=None, mask_fit=None):
    nbin = len(n_on)
    axis = MapAxis.from_energy_bounds(0.1, 10, nbin=nbin, unit="TeV")
    geom = RegionGeom.create("icrs;circle(0, 0, 0.1)", axes=[axis])

    def to_map(values, dtype=float):
        data = np.asarray(values, dtype=dtype).reshape((nbin, 1, 1))
        return RegionNDMap.from_geom(geom, data=data)

    if mask_safe is None:
        mask_safe = [True] * nbin

    dataset = SpectrumDatasetOnOff(
        name="test",
        counts=to_map(n_on),
        counts_off=to_map(n_off),
        acceptance=to_map([1.0] * nbin),
        acceptance_off=to_map([2.0] * nbin),
        mask_safe=to_map(mask_safe, dtype=bool),
    )
    if mask_fit is not None:
        dataset.mask_fit = to_map(mask_fit, dtype=bool)
    return dataset


def set_signal(monkeypatch, dataset, values):
    """Fix the predicted signal counts, standing in for model parameters."""
    signal = dataset.counts.copy()
    signal.data = np.asarray(values, dtype=float).reshape(dataset.counts.data.shape)
    monkeypatch.setattr(dataset, "npred_signal", lambda *args, **kwargs: signal)


def per_bin(dataset):
    return np.ravel(WStatFitStatistic.stat_array_dataset(dataset))


def stat_sum(dataset):
    return WStatFitStatistic.stat_sum_dataset(dataset)


def test_returns_finite_scalar():
    result = stat_sum(make_dataset(N_ON, N_OFF))
    # a sum over bins is a single number: shape ()
    assert np.shape(result) == ()
    assert np.isfinite(result)


def test_equals_sum_of_per_bin_values():
    dataset = make_dataset(N_ON, N_OFF)
    values = per_bin(dataset)
    # expected = w0 + w1 + w2 + w3
    expected = values[0] + values[1] + values[2] + values[3]
    assert stat_sum(dataset) == pytest.approx(expected, rel=1e-10)


def test_additive_over_independent_bins():
    total = stat_sum(make_dataset(N_ON, N_OFF))
    # independent bins: log(L) adds, so total = sum of the one-bin statistics
    expected = sum(stat_sum(make_dataset([on], [off])) for on, off in zip(N_ON, N_OFF))
    assert total == pytest.approx(expected, rel=1e-6)


def test_invariant_under_bin_order():
    forward = stat_sum(make_dataset(N_ON, N_OFF))
    backward = stat_sum(make_dataset(N_ON[::-1], N_OFF[::-1]))
    # w0 + w1 + w2 + w3 = w3 + w2 + w1 + w0
    assert backward == pytest.approx(forward, rel=1e-6)


def test_identical_bins_scale_linearly():
    one = stat_sum(make_dataset([12], [20]))
    three = stat_sum(make_dataset([12] * 3, [20] * 3))
    # three identical bins: w + w + w = 3 * w
    assert three == pytest.approx(3 * one, rel=1e-6)


def test_mask_safe_excludes_bins():
    mask = [True, False, True, False]
    dataset = make_dataset(N_ON, N_OFF, mask_safe=mask)
    values = per_bin(make_dataset(N_ON, N_OFF))
    # only safe bins 0 and 2 enter the fit: w0 + w2
    expected = values[0] + values[2]
    assert stat_sum(dataset) == pytest.approx(expected, rel=1e-6)


def test_mask_fit_excludes_bins():
    mask = [False, True, True, False]
    dataset = make_dataset(N_ON, N_OFF, mask_fit=mask)
    values = per_bin(make_dataset(N_ON, N_OFF))
    # only fit bins 1 and 2: w1 + w2
    expected = values[1] + values[2]
    assert stat_sum(dataset) == pytest.approx(expected, rel=1e-6)


def test_mask_fit_and_mask_safe_combine():
    dataset = make_dataset(
        N_ON,
        N_OFF,
        mask_safe=[True, True, True, False],
        mask_fit=[False, True, True, True],
    )
    values = per_bin(make_dataset(N_ON, N_OFF))
    # safe AND fit = bins 1 and 2: w1 + w2
    expected = values[1] + values[2]
    assert stat_sum(dataset) == pytest.approx(expected, rel=1e-6)


def test_uses_current_signal_prediction(monkeypatch):
    # alpha = 1 / 2, so n_on - alpha * n_off = 10 - 0.5 * 20 = 0 excess
    dataset = make_dataset([10, 10], [20, 20])
    set_signal(monkeypatch, dataset, [0, 0])
    best = stat_sum(dataset)

    set_signal(monkeypatch, dataset, [10, 10])
    worse = stat_sum(dataset)

    # -2 log(L) is lower for a better fit: stat(signal=10) > stat(signal=0)
    assert worse > best


def test_sum_matches_per_bin_with_signal(monkeypatch):
    dataset = make_dataset(N_ON, N_OFF)
    set_signal(monkeypatch, dataset, [2.0, 1.5, 15.0, 0.5])
    values = per_bin(dataset)
    # expected = w0 + w1 + w2 + w3, evaluated at the same signal prediction
    expected = values[0] + values[1] + values[2] + values[3]
    assert stat_sum(dataset) == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: stat_sum_dataset is documented as "Statistic function value per bin", I would expect "statistic summed over the bins used in the fit", since the name says sum and stat_array_dataset already has the per-bin description.
# LOOKS WRONG: stat_array_dataset is declared twice, as "Calculate -2 * log(L)" and as "value per bin", I would expect one declaration, since the second silently replaces the first.

# NOT SETTLED: WStat's formula is not given, so is it the background-profiled -2 log(L) with or without the saturated-model (data-only) terms subtracted?
