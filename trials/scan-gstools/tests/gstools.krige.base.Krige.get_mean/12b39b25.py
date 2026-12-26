import gstools as gs
import numpy as np
import pytest
from gstools.krige.base import Krige


def _model(nugget=0.0):
    return gs.Exponential(dim=1, var=2.0, len_scale=1.0, nugget=nugget)


def _identity_drift(x):
    return x


@pytest.mark.parametrize("post_process", [True, False])
def test_ordinary_two_points_gives_average(post_process):
    krige = Krige(_model(), [[0.0, 1.0]], [1.0, 5.0])
    # By symmetry the weights are equal: (1 + 5) / 2 = 3
    assert krige.get_mean(post_process=post_process) == pytest.approx(3.0)


def test_default_post_process_is_true():
    krige = Krige(_model(), [[0.0, 1.0]], [1.0, 5.0], mean=10.0)
    # Shifted data: -9, -5, raw mean -7; post processed: -7 + 10 = 3
    assert krige.get_mean() == pytest.approx(3.0)


def test_ordinary_raw_mean_is_relative_to_field_mean():
    krige = Krige(_model(), [[0.0, 1.0]], [1.0, 5.0], mean=10.0)
    # ((1 - 10) + (5 - 10)) / 2 = -7
    assert krige.get_mean(post_process=False) == pytest.approx(-7.0)


def test_ordinary_distant_points_gives_arithmetic_mean():
    krige = Krige(_model(), [[0.0, 1000.0, 2000.0]], [1.0, 2.0, 6.0])
    # Correlations of exp(-1000) vanish: (1 + 2 + 6) / 3 = 3
    assert krige.get_mean() == pytest.approx(3.0)


def test_ordinary_clustered_points_is_gls_mean():
    x = np.array([0.0, 0.2, 3.0])
    z = np.array([1.0, 2.0, 7.0])
    krige = Krige(_model(), [x], z)
    # Kriging the mean: mu = (1' C^-1 z) / (1' C^-1 1)
    # with C_ij = 2 * exp(-|x_i - x_j|)
    cov = 2.0 * np.exp(-np.abs(x[:, None] - x[None, :]))
    weights = np.linalg.solve(cov, np.ones(3))
    expected = weights @ z / weights.sum()
    assert krige.get_mean() == pytest.approx(expected)


def test_ordinary_nugget_symmetric_points():
    krige = Krige(_model(nugget=0.5), [[0.0, 1.0]], [2.0, 8.0])
    # Equal errors keep the symmetry: (2 + 8) / 2 = 5
    assert krige.get_mean() == pytest.approx(5.0)


def test_exact_with_nugget_symmetric_points():
    krige = Krige(_model(nugget=0.5), [[0.0, 1.0]], [2.0, 8.0], exact=True)
    # Symmetric configuration: (2 + 8) / 2 = 5
    assert krige.get_mean() == pytest.approx(5.0)


def test_nan_condition_values_are_ignored():
    krige = Krige(_model(), [[0.0, 1.0, 2.0]], [1.0, 5.0, np.nan])
    # Only the first two remain: (1 + 5) / 2 = 3
    assert krige.get_mean() == pytest.approx(3.0)


@pytest.mark.parametrize("post_process, expected", [(True, 4.0), (False, 0.0)])
def test_simple_kriging_mean_is_given_mean(post_process, expected):
    krige = Krige(
        _model(), [[0.0, 1.0]], [1.0, 9.0], mean=4.0, unbiased=False
    )
    # Simple kriging: the mean is known to be 4, so the shifted mean is 0
    assert krige.get_mean(post_process=post_process) == pytest.approx(expected)


def test_simple_kriging_without_mean_is_zero():
    krige = Krige(_model(), [[0.0, 1.0]], [1.0, 9.0], unbiased=False)
    # No mean given, so the known mean of the system is 0
    assert krige.get_mean() == pytest.approx(0.0)


@pytest.mark.parametrize("post_process", [True, False])
def test_constant_trend_is_neglected(post_process):
    krige = Krige(_model(), [[0.0, 1.0]], [11.0, 13.0], trend=10.0)
    # Detrended: 1, 3, mean 2; the trend is not added back
    assert krige.get_mean(post_process=post_process) == pytest.approx(2.0)


def test_callable_trend_is_neglected():
    krige = Krige(
        _model(), [[0.0, 1.0]], [1.0, 5.0], trend=lambda x: 2.0 * x
    )
    # Detrended: 1 - 0 = 1, 5 - 2 = 3, mean (1 + 3) / 2 = 2
    assert krige.get_mean() == pytest.approx(2.0)


@pytest.mark.parametrize(
    "post_process, expected", [(True, np.exp(1.0)), (False, 1.0)]
)
def test_normalizer_ordinary(post_process, expected):
    krige = Krige(
        _model(),
        [[0.0, 1.0]],
        [1.0, np.exp(2.0)],
        normalizer=gs.normalizer.LogNormal,
    )
    # log data: 0, 2, mean 1; back transformed: exp(1)
    assert krige.get_mean(post_process=post_process) == pytest.approx(expected)


@pytest.mark.parametrize(
    "post_process, expected", [(True, np.exp(1.0)), (False, 0.5)]
)
def test_normalizer_with_field_mean(post_process, expected):
    krige = Krige(
        _model(),
        [[0.0, 1.0]],
        [1.0, np.exp(2.0)],
        mean=0.5,
        normalizer=gs.normalizer.LogNormal,
    )
    # Shifted log data: -0.5, 1.5, mean 0.5; exp(0.5 + 0.5) = exp(1)
    assert krige.get_mean(post_process=post_process) == pytest.approx(expected)


@pytest.mark.parametrize("post_process", [True, False])
@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("drift", ["linear", 1, [_identity_drift]])
def test_drift_functions_give_none(drift, unbiased, post_process):
    krige = Krige(
        _model(),
        [[0.0, 1.0, 3.0]],
        [1.0, 2.0, 5.0],
        drift_functions=drift,
        unbiased=unbiased,
    )
    assert krige.get_mean(post_process=post_process) is None


@pytest.mark.parametrize("post_process", [True, False])
def test_external_drift_gives_none(post_process):
    krige = Krige(
        _model(),
        [[0.0, 1.0, 3.0]],
        [1.0, 2.0, 5.0],
        ext_drift=[0.5, 1.5, 2.0],
    )
    assert krige.get_mean(post_process=post_process) is None


@pytest.mark.parametrize("post_process", [True, False])
@pytest.mark.parametrize("unbiased", [True, False])
def test_callable_mean_gives_none(unbiased, post_process):
    krige = Krige(
        _model(),
        [[0.0, 1.0]],
        [1.0, 5.0],
        mean=lambda x: x,
        unbiased=unbiased,
    )
    assert krige.get_mean(post_process=post_process) is None


def test_mean_follows_new_conditions():
    krige = Krige(_model(), [[0.0, 1.0]], [1.0, 5.0])
    krige.set_condition([[0.0, 1.0]], [10.0, 20.0])
    # (10 + 20) / 2 = 15
    assert krige.get_mean() == pytest.approx(15.0)


# LOOKS WRONG: `cond_mean` is documented as "Trend at the conditions" (same text as `cond_trend`), I would expect "Mean at the conditions", since mean and trend are separate inputs.

# NOT SETTLED: whether a numeric `cond_err` is a variance (like the nugget it can replace) or a standard deviation: which is it, given that it changes the estimated mean when errors differ between points?
