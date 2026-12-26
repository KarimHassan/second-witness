import numpy as np
import pytest

import gstools as gs
from gstools.mps.direct_sampling import DirectSampling

X = np.array([0.0, 1.0, 2.0])
Y = np.array([0.0, 1.0, 2.0, 3.0])
SHAPE = (3, 4)


def make_sim(categorical=False, **kwargs):
    data = np.indices((20, 20)).sum(axis=0) % 3.0
    ti = gs.mps.TrainingImage(data, categorical=categorical)
    model = gs.mps.MPSModel(ti, scan_fraction=0.5, threshold=0.05)
    return DirectSampling(model, seed=42, **kwargs)


def make_positioned(**kwargs):
    sim = make_sim(**kwargs)
    sim.set_pos([X, Y], "structured")
    return sim


def raw_values():
    # 3 x 4 values: 0.0, 0.1, ..., 1.1
    return np.arange(12, dtype=float).reshape(SHAPE) / 10.0


def trend(x, y):
    return 100.0 * x + 10.0 * y


def trend_values():
    # trend at (x[i], y[j]) = 100*i + 10*j
    return np.array(
        [
            [0.0, 10.0, 20.0, 30.0],
            [100.0, 110.0, 120.0, 130.0],
            [200.0, 210.0, 220.0, 230.0],
        ]
    )


def test_defaults_leave_values_unchanged_and_store_as_field():
    sim = make_positioned()
    out = sim.post_field(raw_values())
    # no mean, normalizer or trend: output = input
    np.testing.assert_allclose(out, raw_values())
    np.testing.assert_allclose(sim["field"], raw_values())
    np.testing.assert_allclose(sim.field, raw_values())
    assert "field" in sim.field_names


def test_mean_is_added():
    sim = make_positioned(mean=10.0)
    out = sim.post_field(raw_values())
    # output = raw + 10
    np.testing.assert_allclose(out, raw_values() + 10.0)
    np.testing.assert_allclose(sim["field"], raw_values() + 10.0)


def test_trend_is_added_on_structured_grid():
    sim = make_positioned(trend=trend)
    out = sim.post_field(raw_values())
    # output = raw + 100*x + 10*y
    np.testing.assert_allclose(out, raw_values() + trend_values())


def test_normalizer_denormalizes():
    sim = make_positioned(normalizer=gs.normalizer.LogNormal)
    out = sim.post_field(raw_values())
    # log-normal denormalization: exp(raw)
    np.testing.assert_allclose(out, np.exp(raw_values()))


def test_order_is_mean_then_denormalize_then_trend():
    sim = make_positioned(
        mean=0.5, normalizer=gs.normalizer.LogNormal, trend=trend
    )
    out = sim.post_field(raw_values())
    # Field processing: denormalize(raw + mean) + trend
    expected = np.exp(raw_values() + 0.5) + trend_values()
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(sim["field"], expected)


def test_process_false_skips_all_processing():
    sim = make_positioned(
        mean=10.0, normalizer=gs.normalizer.LogNormal, trend=trend
    )
    out = sim.post_field(raw_values(), process=False)
    # no processing: output = raw
    np.testing.assert_allclose(out, raw_values())
    np.testing.assert_allclose(sim["field"], raw_values())


def test_custom_name():
    sim = make_positioned(mean=2.0)
    out = sim.post_field(raw_values(), name="custom")
    # raw + 2
    np.testing.assert_allclose(out, raw_values() + 2.0)
    np.testing.assert_allclose(sim["custom"], raw_values() + 2.0)
    np.testing.assert_allclose(sim.custom, raw_values() + 2.0)
    assert "custom" in sim.field_names
    assert "field" not in sim.field_names


def test_save_false_returns_processed_without_storing():
    sim = make_positioned(mean=2.0)
    out = sim.post_field(raw_values(), name="custom", save=False)
    # raw + 2
    np.testing.assert_allclose(out, raw_values() + 2.0)
    assert "custom" not in sim.field_names
    assert not hasattr(sim, "custom")


def test_save_false_keeps_previously_stored_field():
    sim = make_positioned()
    sim.post_field(raw_values())
    sim.post_field(raw_values() + 5.0, save=False)
    # the stored field is still the first one
    np.testing.assert_allclose(sim["field"], raw_values())


def test_storing_again_overwrites_without_duplicate_name():
    sim = make_positioned()
    sim.post_field(raw_values())
    sim.post_field(raw_values() + 1.0)
    # second call replaces the first: raw + 1
    np.testing.assert_allclose(sim["field"], raw_values() + 1.0)
    assert list(sim.field_names).count("field") == 1


def test_after_simulation_applies_mean_to_given_values():
    sim = make_sim(mean=10.0)
    sim([X, Y])
    out = sim.post_field(raw_values(), name="extra")
    # raw + 10, using the positions of the simulation
    np.testing.assert_allclose(out, raw_values() + 10.0)


def test_new_field_after_categorical_simulation_is_transformable():
    sim = make_sim(categorical=True)
    sim([X, Y])
    sim.post_field(raw_values(), name="extra", process=False)
    out = sim.transform(
        "function", field="extra", store=False, function=lambda v: 2.0 * v
    )
    # a non-categorical field: 2 * raw
    np.testing.assert_allclose(out, 2.0 * raw_values())


@pytest.mark.parametrize("save", [True, False])
def test_return_shape_matches_grid(save):
    sim = make_positioned(mean=1.0)
    out = sim.post_field(raw_values(), save=save)
    # one value per grid node: len(X) x len(Y) = 3 x 4
    assert out.shape == SHAPE


# NOT SETTLED: with a multivariate TI and per-variable mappings, which mean, normalizer and trend does post_field apply for a given name, especially a name that is not a variable?
# NOT SETTLED: does "newly stored" include overwriting an existing categorical field under the same name, or only storing under a name not used before?
