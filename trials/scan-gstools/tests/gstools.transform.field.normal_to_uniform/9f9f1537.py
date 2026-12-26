import numpy as np
import pytest

import gstools as gs
from gstools.transform.field import normal_to_uniform

# standard normal CDF: Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
PHI_1 = 0.8413447460685429  # 0.5 * (1 + erf(1 / sqrt(2)))
PHI_M1 = 0.15865525393145707  # 1 - PHI_1
PHI_SQRT2 = 0.9213503964748575  # 0.5 * (1 + erf(1))
PHI_MSQRT2 = 0.07864960352514251  # 1 - PHI_SQRT2

# mean 0, variance (2 + 0 + 0 + 2) / 4 = 1, so sample and model moments agree
STANDARD = np.array([-np.sqrt(2.0), 0.0, 0.0, np.sqrt(2.0)])
EXPECTED = np.array([PHI_MSQRT2, 0.5, 0.5, PHI_SQRT2])


def make_field(values, mean=0.0, var=1.0):
    model = gs.Gaussian(dim=1, var=var, len_scale=1.0)
    fld = gs.Field(model, mean=mean)
    pos = np.arange(len(values), dtype=float)
    fld(pos, field=np.array(values, dtype=float), post_process=False)
    return fld


def test_default_maps_through_normal_cdf():
    fld = make_field(STANDARD)
    result = normal_to_uniform(fld)
    # 0 + (1 - 0) * Phi(z) for z = -sqrt(2), 0, 0, sqrt(2)
    np.testing.assert_allclose(result, EXPECTED)


@pytest.mark.parametrize(
    "low, high, expected",
    [
        # 2 + (6 - 2) * p
        (2.0, 6.0, [2 + 4 * PHI_MSQRT2, 4.0, 4.0, 2 + 4 * PHI_SQRT2]),
        # -3 + (-1 - -3) * p
        (-3.0, -1.0, [-3 + 2 * PHI_MSQRT2, -2.0, -2.0, -3 + 2 * PHI_SQRT2]),
        # -1 + (1 - -1) * p
        (-1.0, 1.0, [-1 + 2 * PHI_MSQRT2, 0.0, 0.0, -1 + 2 * PHI_SQRT2]),
    ],
)
def test_custom_bounds(low, high, expected):
    fld = make_field(STANDARD)
    result = normal_to_uniform(fld, low=low, high=high)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_nonzero_mean_and_non_unit_variance():
    # mean (3 + 7 + 3 + 7) / 4 = 5, variance 2**2 = 4
    fld = make_field([3.0, 7.0, 3.0, 7.0], mean=5.0, var=4.0)
    result = normal_to_uniform(fld)
    # z = (3 - 5) / 2 = -1 and (7 - 5) / 2 = 1
    np.testing.assert_allclose(result, [PHI_M1, PHI_1, PHI_M1, PHI_1])


def test_normal_quantiles_become_evenly_spaced():
    from statistics import NormalDist

    n = 2000
    # p_i = (i + 0.5) / n
    probs = (np.arange(n) + 0.5) / n
    values = [NormalDist().inv_cdf(p) for p in probs]
    fld = make_field(values)
    result = normal_to_uniform(fld)
    # CDF of the i-th normal quantile is p_i
    np.testing.assert_allclose(result, probs, atol=1e-3)


def test_store_true_overwrites_input_field():
    fld = make_field(STANDARD)
    normal_to_uniform(fld, store=True)
    np.testing.assert_allclose(fld.field, EXPECTED)


def test_store_false_leaves_field_unchanged():
    fld = make_field(STANDARD)
    result = normal_to_uniform(fld, store=False)
    np.testing.assert_allclose(result, EXPECTED)
    np.testing.assert_allclose(fld.field, STANDARD)


def test_store_under_given_name():
    fld = make_field(STANDARD)
    normal_to_uniform(fld, store="uniform")
    np.testing.assert_allclose(getattr(fld, "uniform"), EXPECTED)
    np.testing.assert_allclose(fld.field, STANDARD)


def test_transforms_named_field():
    fld = make_field(STANDARD)
    fld.post_field(STANDARD[::-1].copy(), name="other", process=False)
    normal_to_uniform(fld, field="other")
    # reversed input gives reversed output
    np.testing.assert_allclose(fld.other, EXPECTED[::-1])
    np.testing.assert_allclose(fld.field, STANDARD)


@pytest.mark.parametrize("keep_mean", [True, False])
def test_process_without_trend_normalizer_or_mean_changes_nothing(keep_mean):
    fld = make_field(STANDARD)
    result = normal_to_uniform(fld, process=True, keep_mean=keep_mean)
    # no trend, identity normalizer and zero mean: same as Phi(z)
    np.testing.assert_allclose(result, EXPECTED)


# LOOKS WRONG: the summary says the result is uniform on [0, 1], but I would expect "uniform on [low, high]", because `low` and `high` set the bounds and [0, 1] is only their default.

# NOT SETTLED: the normal distribution's parameters are not defined; should its mean and variance come from the Field (mean, model variance or sill including nugget) or be estimated from the data?
# NOT SETTLED: with process=True and a nonzero mean, trend or normalizer, should these be re-applied to the uniform values, and what exactly does keep_mean retain?
