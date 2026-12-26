import numpy as np
import pytest

import gstools as gs
from gstools.mps import MPSModel, TrainingImage, Variable
from gstools.mps.direct_sampling import DirectSampling

X = np.arange(4.0)
Y = np.arange(5.0)
SHAPE = (4, 5)


def make_sim(categorical=False, **kwargs):
    data = np.indices((10, 10)).sum(axis=0) % 3.0
    ti = TrainingImage(Variable("a", data, categorical=categorical))
    sim = DirectSampling(MPSModel(ti, scan_fraction=0.5), seed=3, **kwargs)
    sim.set_pos([X, Y], "structured")
    return sim


def values():
    return np.arange(20.0).reshape(SHAPE)


def test_defaults_leave_values_unchanged_and_store_as_field():
    sim = make_sim()
    out = sim.post_field(values())
    # default mean, normalizer and trend leave values unchanged: 0, 1, ..., 19
    expected = np.arange(20.0).reshape(SHAPE)
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(sim.field, expected)
    assert "field" in sim.field_names


def test_mean_is_added():
    sim = make_sim(mean=10.0)
    out = sim.post_field(values())
    # value + 10: 10, 11, ..., 29
    expected = np.arange(10.0, 30.0).reshape(SHAPE)
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(sim.field, expected)


def test_trend_is_evaluated_on_structured_grid():
    sim = make_sim(trend=lambda x, y: x + 10.0 * y)
    out = sim.post_field(np.zeros(SHAPE))
    # 0 + x_i + 10 * y_j with x_i = i (0..3) and y_j = j (0..4)
    expected = np.array([[i + 10.0 * j for j in range(5)] for i in range(4)])
    np.testing.assert_allclose(out, expected)


def test_mean_then_denormalize_then_trend():
    sim = make_sim(
        mean=np.log(3.0),
        normalizer=gs.normalizer.LogNormal(),
        trend=lambda x, y: x + 10.0 * y,
    )
    out = sim.post_field(np.full(SHAPE, np.log(2.0)))
    # exp(log 2 + log 3) + x_i + 10 * y_j = 6 + i + 10 j
    expected = np.array([[6.0 + i + 10.0 * j for j in range(5)] for i in range(4)])
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(sim.field, expected)


def test_process_false_skips_transformations():
    sim = make_sim(
        mean=10.0,
        normalizer=gs.normalizer.LogNormal(),
        trend=lambda x, y: x + y,
    )
    out = sim.post_field(values(), process=False)
    # no processing: 0, 1, ..., 19
    expected = np.arange(20.0).reshape(SHAPE)
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(sim.field, expected)


def test_save_false_returns_processed_values_without_storing():
    sim = make_sim(mean=2.0)
    out = sim.post_field(values(), name="unsaved", save=False)
    # value + 2: 2, 3, ..., 21
    np.testing.assert_allclose(out, np.arange(2.0, 22.0).reshape(SHAPE))
    assert "unsaved" not in sim.field_names
    assert not hasattr(sim, "unsaved")


def test_save_false_keeps_previously_stored_field():
    sim = make_sim()
    sim.post_field(values())
    sim.post_field(np.zeros(SHAPE), save=False)
    # the first stored values remain: 0, 1, ..., 19
    np.testing.assert_allclose(sim.field, np.arange(20.0).reshape(SHAPE))


def test_custom_name_is_stored_separately():
    sim = make_sim()
    sim.post_field(values())
    sim.post_field(np.ones(SHAPE), name="other")
    assert "other" in sim.field_names
    # "other" holds ones, "field" still holds 0, 1, ..., 19
    np.testing.assert_allclose(sim.other, np.ones(SHAPE))
    np.testing.assert_allclose(sim.field, np.arange(20.0).reshape(SHAPE))


def test_storing_same_name_overwrites():
    sim = make_sim()
    sim.post_field(values(), name="other")
    sim.post_field(np.full(SHAPE, 7.0), name="other")
    # the latest values win: all 7
    np.testing.assert_allclose(sim.other, np.full(SHAPE, 7.0))
    assert list(sim.field_names).count("other") == 1


def test_newly_stored_field_over_categorical_result_is_not_categorical():
    sim = make_sim(categorical=True)
    sim([X, Y], seed=1)
    sim.post_field(np.linspace(0.0, 1.9, 20).reshape(SHAPE), process=False)
    out = sim.transform(
        "binary", store=False, divide=1.0, upper=5.0, lower=-5.0
    )
    # values are 0.1 * k for k = 0..19; k <= 10 gives <= 1.0 (up to rounding),
    # so compare away from the divide: k <= 9 -> -5, k >= 11 -> 5
    flat = np.asarray(out).ravel()
    np.testing.assert_allclose(flat[:10], np.full(10, -5.0))
    np.testing.assert_allclose(flat[11:], np.full(9, 5.0))


# NOT SETTLED: post_field with per-variable mappings for mean, normalizer or trend, Should name="a" select the settings for variable "a", and which settings apply to a name that is not a variable, such as the default "field"?
