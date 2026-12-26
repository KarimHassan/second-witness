import numpy as np
import pytest

from gstools.mps.training_image import Variable


def _data():
    # 4x5 grid holding the values 0..19 as floats
    return np.arange(20, dtype=float).reshape(4, 5)


def _categories():
    # checkerboard with the two categories 0.0 and 1.0
    return np.indices((4, 5)).sum(axis=0) % 2.0


def test_default_distance_categorical():
    var = Variable("facies", _categories())
    # documented default: "l1"
    assert var.distance == "l1"


def test_default_distance_continuous():
    var = Variable("perm", _data(), categorical=False)
    # documented default: "l1"
    assert var.distance == "l1"


def test_explicit_l1_categorical():
    var = Variable("facies", _categories(), distance="l1")
    # categorical variables accept "l1"
    assert var.distance == "l1"


@pytest.mark.parametrize("metric", ["l1", "l2", "variation"])
def test_named_continuous_metric_is_reported(metric):
    var = Variable("perm", _data(), categorical=False, distance=metric)
    # the property is the metric string that was configured
    assert var.distance == metric


@pytest.mark.parametrize("metric", ["l3", "l1.5"])
def test_lp_metric_is_reported(metric):
    var = Variable("perm", _data(), categorical=False, distance=metric)
    # "lp" with p = 3 gives "l3"; with p = 1.5 gives "l1.5"
    assert var.distance == metric


def test_variation_with_exponent_is_reported_as_variation_kind():
    var = Variable("perm", _data(), categorical=False, distance="variation2")
    # "variation<p>" with p = 2; only the metric family is checked
    assert var.distance.startswith("variation")


@pytest.mark.parametrize("metric", ["l1", "l2", "variation"])
def test_distance_is_str(metric):
    var = Variable("perm", _data(), categorical=False, distance=metric)
    assert isinstance(var.distance, str)


def test_distance_with_nan_data():
    data = _data()
    data[1, 2] = np.nan
    var = Variable("perm", data, categorical=False, distance="l2")
    # NaN cells do not change the configured metric
    assert var.distance == "l2"


def test_replace_of_other_setting_keeps_distance():
    var = Variable("perm", _data(), categorical=False, distance="l2")
    new = var.replace(n_neighbors=4)
    # only n_neighbors is overridden, so the metric stays "l2"
    assert new.distance == "l2"


def test_replace_distance_changes_only_new_variable():
    var = Variable("perm", _data(), categorical=False, distance="l1")
    new = var.replace(distance="l2")
    # the new object takes the override "l2"; the original keeps "l1"
    assert new.distance == "l2"
    assert var.distance == "l1"


def test_distance_is_read_only():
    var = Variable("perm", _data(), categorical=False)
    with pytest.raises(AttributeError):
        var.distance = "l2"
    # value is still the default "l1"
    assert var.distance == "l1"


@pytest.mark.parametrize("metric", ["l2", "variation"])
def test_categorical_rejects_non_l1_distance(metric):
    with pytest.raises(ValueError):
        Variable("facies", _categories(), distance=metric)


# LOOKS WRONG: "lp" (p > 0) is described as a distance metric, I would expect p >= 1, because for p < 1 the Lp form breaks the triangle inequality and is not a metric.

# NOT SETTLED: for "variation<p>" input such as "variation2", should `distance` return the full string or just "variation" (which `variation_p_norm` refers to)?
