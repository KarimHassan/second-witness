import numpy as np
import pytest

from gstools.covmodel import Exponential, Gaussian, Spherical
from gstools.covmodel.base import SumModel


def make_model(variances, len_scales=(1.0, 2.0, 3.0), **kwargs):
    classes = (Gaussian, Exponential, Spherical)
    subs = [
        cls(dim=3, var=var, len_scale=length)
        for cls, var, length in zip(classes, variances, len_scales)
    ]
    return SumModel(*subs, **kwargs)


def assert_proportional(ratios, variances):
    # ratio_i / ratio_0 must equal var_i / var_0, whatever the common reference
    ratios = np.asarray(ratios, dtype=float)
    variances = np.asarray(variances, dtype=float)
    np.testing.assert_allclose(
        ratios / ratios[0], variances / variances[0], rtol=1e-10
    )


@pytest.mark.parametrize("variances", [(1.0, 3.0), (2.0, 3.0, 5.0)])
def test_ratios_is_array_with_one_entry_per_sub_model(variances):
    model = make_model(variances)
    ratios = model.ratios
    assert isinstance(ratios, np.ndarray)
    # one sub-model per given variance: 2 or 3 entries
    assert ratios.shape == (len(variances),)
    assert np.all(np.isfinite(ratios))
    assert np.all(ratios > 0)


def test_ratios_follow_sub_model_variances():
    model = make_model((2.0, 3.0, 5.0))
    # relative to the first entry: 2/2=1, 3/2=1.5, 5/2=2.5
    assert_proportional(model.ratios, (2.0, 3.0, 5.0))


def test_ratios_equal_for_equal_variances():
    model = make_model((4.0, 4.0, 4.0))
    ratios = model.ratios
    # equal variances: each entry over the first is 4/4=1
    np.testing.assert_allclose(ratios / ratios[0], [1.0, 1.0, 1.0])


def test_ratios_follow_vars_argument():
    # vars resets the present variances (1, 1) to (6, 2)
    model = make_model((1.0, 1.0), vars=[6.0, 2.0])
    # relative to the first entry: 6/6=1, 2/6=1/3
    assert_proportional(model.ratios, (6.0, 2.0))


def test_ratios_follow_sub_model_order():
    forward = make_model((1.0, 4.0)).ratios
    backward = make_model((4.0, 1.0)).ratios
    # forward: second/first = 4/1 = 4
    assert forward[1] / forward[0] == pytest.approx(4.0)
    # backward: second/first = 1/4 = 0.25
    assert backward[1] / backward[0] == pytest.approx(0.25)


def test_ratios_unchanged_when_total_variance_is_reset():
    model = make_model((2.0, 3.0, 5.0))
    before = np.array(model.ratios, copy=True)
    # old total 2+3+5=10, new total 30: every variance is scaled by 30/10=3
    model.var = 30.0
    np.testing.assert_allclose(model.ratios, before, rtol=1e-10)
    # scaled variances 6, 9, 15 keep the proportions 2:3:5
    assert_proportional(model.ratios, (6.0, 9.0, 15.0))


def test_ratios_unchanged_by_total_variance_argument():
    model = make_model((2.0, 6.0), var=2.0)
    # old total 8, new total 2: variances 2*0.25=0.5 and 6*0.25=1.5
    assert_proportional(model.ratios, (0.5, 1.5))


def test_ratios_independent_of_nugget():
    without = make_model((2.0, 3.0), nugget=0.0).ratios
    with_nugget = make_model((2.0, 3.0), nugget=7.0).ratios
    # the nugget is not part of any sub-model variance, so 3/2=1.5 in both
    np.testing.assert_allclose(with_nugget, without, rtol=1e-10)


def test_ratios_independent_of_length_scales():
    short = make_model((2.0, 3.0), len_scales=(1.0, 2.0)).ratios
    long = make_model((2.0, 3.0), len_scales=(50.0, 0.5)).ratios
    # variances are 2 and 3 in both models, so second/first = 1.5 in both
    np.testing.assert_allclose(long, short, rtol=1e-10)


# LOOKS WRONG: "This value will be ignored, if multiple len_scales are given" (anis), I would expect it to refer to multiple values of len_scale, because len_scales holds one length per sub-model and not one per direction.
# LOOKS WRONG: opt_arg mentions "length_scale_<i>" and "length_scales", I would expect "len_scale_<i>" and "len_scales", because the documented parameter is len_scales.
# NOT SETTLED: "Variance ratios" has no formula; is each entry the sub-model variance divided by the total variance (summing to 1), or by some other reference such as one sub-model's variance?
