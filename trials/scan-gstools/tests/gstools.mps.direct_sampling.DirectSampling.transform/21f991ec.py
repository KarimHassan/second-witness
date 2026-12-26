import gstools as gs
import numpy as np
import pytest

from gstools.mps.direct_sampling import DirectSampling

POS = [np.arange(10.0), np.arange(10.0)]
# training image values are only 0, 1 and 2
TI_DATA = np.indices((20, 20)).sum(axis=0) % 3.0


def make_single(**kwargs):
    ti = gs.mps.TrainingImage(TI_DATA)
    model = gs.mps.MPSModel(ti, scan_fraction=0.5, threshold=0.05)
    sim = DirectSampling(model, seed=42, **kwargs)
    sim(POS, seed=1)
    return sim


def make_multi(**kwargs):
    ti = gs.mps.TrainingImage(
        [
            gs.mps.Variable("a", TI_DATA, categorical=False),
            gs.mps.Variable("b", TI_DATA, categorical=False),
        ]
    )
    model = gs.mps.MPSModel(ti, scan_fraction=0.5)
    sim = DirectSampling(model, seed=42, **kwargs)
    sim(POS, seed=1)
    return sim


def test_binary_returns_two_level_field():
    sim = make_single()
    before = np.array(sim["field"], copy=True)
    result = sim.transform("binary", divide=0.5, upper=7.0, lower=-3.0)
    # value 0 is below 0.5 -> -3; values 1 and 2 are above 0.5 -> 7
    expected = np.where(before > 0.5, 7.0, -3.0)
    assert result.shape == (10, 10)
    np.testing.assert_allclose(result, expected)


def test_binary_default_store_overwrites_field():
    sim = make_single()
    before = np.array(sim["field"], copy=True)
    sim.transform("binary", divide=1.5, upper=5.0, lower=4.0)
    # values 0, 1 -> 4; value 2 -> 5
    np.testing.assert_allclose(sim["field"], np.where(before > 1.5, 5.0, 4.0))


def test_store_false_keeps_stored_field():
    sim = make_single()
    before = np.array(sim["field"], copy=True)
    result = sim.transform(
        "binary", store=False, divide=0.5, upper=7.0, lower=-3.0
    )
    # 0 -> -3; 1, 2 -> 7
    np.testing.assert_allclose(result, np.where(before > 0.5, 7.0, -3.0))
    np.testing.assert_allclose(sim["field"], before)


def test_store_under_new_name():
    sim = make_single()
    before = np.array(sim["field"], copy=True)
    sim.transform("binary", store="flag", divide=0.5, upper=1.0, lower=0.0)
    # 0 -> 0; 1, 2 -> 1
    np.testing.assert_allclose(sim["flag"], np.where(before > 0.5, 1.0, 0.0))
    np.testing.assert_allclose(sim["field"], before)


def test_process_false_acts_on_stored_values_including_mean():
    sim = make_single(mean=10.0)
    before = np.array(sim["field"], copy=True)
    # stored values are TI values + 10, i.e. 10, 11 or 12
    assert before.min() >= 10.0
    result = sim.transform("binary", divide=10.5, upper=1.0, lower=0.0)
    # 10 -> 0; 11, 12 -> 1
    np.testing.assert_allclose(result, np.where(before > 10.5, 1.0, 0.0))


def test_process_true_removes_and_restores_mean():
    sim = make_single(mean=10.0)
    before = np.array(sim["field"], copy=True)
    result = sim.transform(
        "binary", process=True, divide=0.5, upper=7.0, lower=-3.0
    )
    # raw = stored - 10; raw > 0.5 -> 7 + 10 = 17; else -3 + 10 = 7
    expected = np.where(before - 10.0 > 0.5, 17.0, 7.0)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("name, other", [("a", "b"), ("b", "a")])
def test_multivariate_transforms_only_named_variable(name, other):
    sim = make_multi()
    before = np.array(sim[name], copy=True)
    other_before = np.array(sim[other], copy=True)
    result = sim.transform(
        "binary", field=name, divide=0.5, upper=7.0, lower=-3.0
    )
    # 0 -> -3; 1, 2 -> 7
    expected = np.where(before > 0.5, 7.0, -3.0)
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(sim[name], expected)
    np.testing.assert_allclose(sim[other], other_before)


def test_multivariate_process_true_uses_variable_mean():
    sim = make_multi(mean={"a": 10.0})
    before = np.array(sim["a"], copy=True)
    result = sim.transform(
        "binary", field="a", process=True, divide=0.5, upper=7.0, lower=-3.0
    )
    # raw = a - 10; raw > 0.5 -> 7 + 10 = 17; else -3 + 10 = 7
    expected = np.where(before - 10.0 > 0.5, 17.0, 7.0)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "method",
    [
        "discrete",
        "zinnharvey",
        "normal_force_moments",
        "normal_to_uniform",
        "normal_to_arcsin",
        "normal_to_uquad",
        "binary",
    ],
)
def test_covariance_model_methods_raise(method):
    sim = make_single()
    kwargs = {}
    if method == "discrete":
        kwargs["values"] = [0.0, 1.0]
    with pytest.raises(ValueError):
        sim.transform(method, **kwargs)


@pytest.mark.parametrize("kwargs", [{"upper": 1.0}, {"lower": 0.0}])
def test_binary_with_only_one_level_raises(kwargs):
    sim = make_single()
    with pytest.raises(ValueError):
        sim.transform("binary", **kwargs)


# NOT SETTLED: `binary` with `upper` and `lower` but no `divide` has no stated dividing value here; should it be the instance's (per-variable) mean, and what is it when `mean` is unset?
