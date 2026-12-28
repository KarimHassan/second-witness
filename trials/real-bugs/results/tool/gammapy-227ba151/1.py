import numpy as np
import pytest

from gammapy.datasets import MapDatasetOnOff
from gammapy.maps import Map, MapAxis, RegionGeom
from gammapy.stats.fit_statistics import WStatFitStatistic


def make_dataset(n_on, n_off, acceptance=1.0, acceptance_off=5.0):
    n_bins = len(n_on)
    axis = MapAxis.from_edges(
        np.logspace(0, 1, n_bins + 1), unit="TeV", name="energy", interp="log"
    )
    geom = RegionGeom.create("icrs;circle(0, 0, 0.1)", axes=[axis])

    def make_map(values):
        data = np.asarray(values, dtype=float).reshape(geom.data_shape)
        return Map.from_geom(geom, data=data)

    return MapDatasetOnOff(
        counts=make_map(n_on),
        counts_off=make_map(n_off),
        acceptance=make_map(np.full(n_bins, acceptance)),
        acceptance_off=make_map(np.full(n_bins, acceptance_off)),
    )


CASES = [
    ([7], [12]),
    ([3, 8, 15], [10, 20, 5]),
    ([0, 4, 0, 9], [6, 0, 0, 11]),
    ([120, 90, 60, 30, 10], [200, 180, 150, 100, 40]),
]


@pytest.mark.parametrize("n_on,n_off", CASES)
def test_stat_sum_is_scalar_and_finite(n_on, n_off):
    result = WStatFitStatistic.stat_sum_dataset(make_dataset(n_on, n_off))

    # A sum over all bins is a single finite number
    assert np.ndim(result) == 0
    assert np.isfinite(result)


@pytest.mark.parametrize("n_on,n_off", CASES)
def test_stat_sum_equals_sum_of_stat_array(n_on, n_off):
    dataset = make_dataset(n_on, n_off)
    per_bin = WStatFitStatistic.stat_array_dataset(dataset)

    result = WStatFitStatistic.stat_sum_dataset(dataset)

    # expected = per_bin[0] + per_bin[1] + ... (no mask is set, so every bin counts)
    expected = np.sum(per_bin)
    assert result == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_stat_sum_is_additive_over_bins():
    n_on = [3, 8, 15]
    n_off = [10, 20, 5]

    result = WStatFitStatistic.stat_sum_dataset(make_dataset(n_on, n_off))

    # expected = stat(3, 10) + stat(8, 20) + stat(15, 5), each as a one-bin dataset
    expected = sum(
        WStatFitStatistic.stat_sum_dataset(make_dataset([on], [off]))
        for on, off in zip(n_on, n_off)
    )
    assert result == pytest.approx(expected, rel=1e-10)


def test_stat_sum_does_not_depend_on_bin_order():
    forward = make_dataset([3, 8, 15], [10, 20, 5])
    backward = make_dataset([15, 8, 3], [5, 20, 10])

    # expected: the same three terms added in reverse order give the same total
    expected = WStatFitStatistic.stat_sum_dataset(forward)
    result = WStatFitStatistic.stat_sum_dataset(backward)
    assert result == pytest.approx(expected, rel=1e-10)


def test_stat_sum_of_repeated_bins_scales_with_number_of_bins():
    single = WStatFitStatistic.stat_sum_dataset(make_dataset([9], [14]))

    result = WStatFitStatistic.stat_sum_dataset(make_dataset([9] * 4, [14] * 4))

    # expected = single + single + single + single = 4 * single
    expected = 4 * single
    assert result == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: stat_sum_dataset is documented as "Statistic function value per bin", I would expect the total summed over bins, because its name says sum and stat_array_dataset has the same text.
# LOOKS WRONG: stat_array_dataset is listed twice ("Calculate -2 * log(L)" and "value per bin"), I would expect one definition, because in Python the second silently replaces the first.
# NOT SETTLED: a dataset with mask_fit or mask_safe could be summed over all bins or only the unmasked ones; which bins should stat_sum_dataset include?
