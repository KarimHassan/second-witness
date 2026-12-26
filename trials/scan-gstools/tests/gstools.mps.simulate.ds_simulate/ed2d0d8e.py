import numpy as np
import pytest

from gstools.mps import TrainingImage, Variable
from gstools.mps.simulate import ds_simulate

# TI: a = (i + j) % 3, so a is in {0, 1, 2}; b = 10*a + 1, so b is in {1, 11, 21}.
A = (np.add.outer(np.arange(9), np.arange(9)) % 3).astype(float)
B = 10.0 * A + 1.0
SHAPE = (5, 6)


def make_ti():
    # ASSUMPTION: the TrainingImage/Variable constructors are not part of the
    # documentation these tests were written from. Only this helper relies on
    # them; if it raises, adapt it to the real constructors.
    return TrainingImage(
        {
            "a": Variable(A.copy(), n_neighbors=4),
            "b": Variable(B.copy(), n_neighbors=4),
        }
    )


def run(shape=SHAPE, seed=1, rng_path=None, threshold=None, **kwargs):
    if rng_path is None:
        rng_path = np.random.RandomState(seed)
    return ds_simulate(
        make_ti(),
        shape,
        threshold,
        1.0,
        rng_path,
        np.random.RandomState(seed + 100),
        **kwargs,
    )


def raster_nodes(shape):
    return np.array(list(np.ndindex(*shape)))


def assert_joint_ti_values(a, b):
    assert np.all(np.isin(a, [0.0, 1.0, 2.0]))
    # each node is one TI cell, so b = 10*a + 1 at every node
    np.testing.assert_array_equal(b, 10.0 * a + 1.0)


def assert_same(first, second):
    for name in ("a", "b"):
        np.testing.assert_array_equal(first[name], second[name])


@pytest.mark.parametrize("path", ["random", "sequential"])
@pytest.mark.parametrize("scan_path", ["sequential", "random"])
@pytest.mark.parametrize("threshold", [None, 0.1])
def test_returns_one_field_per_variable_with_joint_ti_values(
    path, scan_path, threshold
):
    out = run(path=path, scan_path=scan_path, threshold=threshold)
    assert isinstance(out, dict)
    assert set(out) == {"a", "b"}
    assert out["a"].shape == SHAPE
    assert out["b"].shape == SHAPE
    assert_joint_ti_values(out["a"], out["b"])


@pytest.mark.parametrize("value", [0, 1, 2])
def test_collocated_condition_selects_matching_ti_cell(value):
    # A single node has no neighbors, so only the h = 0 constraint counts.
    # An exact match for a exists in the TI, hence b = 10*value + 1.
    out = run(shape=(1, 1), conditions={(0, 0): {"a": float(value)}})
    assert out["a"][0, 0] == value
    assert out["b"][0, 0] == 10 * value + 1


def test_dict_conditions_are_honored():
    cond = {(0, 0): {"a": 2.0, "b": 21.0}, (3, 4): {"a": 1.0, "b": 11.0}}
    out = run(conditions=cond)
    assert out["a"][0, 0] == 2.0
    assert out["b"][0, 0] == 21.0  # 10*2 + 1
    assert out["a"][3, 4] == 1.0
    assert out["b"][3, 4] == 11.0  # 10*1 + 1
    assert np.all(np.isfinite(out["a"]))
    assert np.all(np.isfinite(out["b"]))


def test_array_conditions_with_nan_are_honored():
    nodes = (np.array([0, 3]), np.array([0, 4]))
    values = {"a": np.array([2.0, np.nan]), "b": np.array([np.nan, 11.0])}
    out = run(conditions=(nodes, values))
    assert out["a"][0, 0] == 2.0
    assert out["b"][3, 4] == 11.0
    # NaN marks "not conditioned", so those entries must still be simulated
    assert np.isfinite(out["b"][0, 0])
    assert np.isfinite(out["a"][3, 4])


def test_partial_condition_is_not_overwritten_by_pasted_cell():
    # b = 7 does not occur in the TI; conditioning data must be kept anyway
    out = run(conditions={(2, 2): {"b": 7.0}})
    assert out["b"][2, 2] == 7.0
    assert out["a"][2, 2] in (0.0, 1.0, 2.0)


@pytest.mark.parametrize("passes", [0, 2])
def test_inactive_cells_remain_nan(passes):
    mask = np.ones(SHAPE, dtype=bool)
    mask[1:3, 2:5] = False
    out = run(active_mask=mask, post_processing=passes)
    for name in ("a", "b"):
        assert np.all(np.isnan(out[name][~mask]))
        assert np.all(np.isfinite(out[name][mask]))
    assert_joint_ti_values(out["a"][mask], out["b"][mask])


def test_condition_on_inactive_cell_raises():
    mask = np.ones(SHAPE, dtype=bool)
    mask[0, 0] = False
    with pytest.raises(ValueError):
        run(active_mask=mask, conditions={(0, 0): {"a": 1.0}})


def test_all_true_active_mask_matches_none():
    assert_same(run(), run(active_mask=np.ones(SHAPE, dtype=bool)))


def test_same_seeds_reproduce_result():
    assert_same(run(seed=5), run(seed=5))


@pytest.mark.parametrize("path", ["sequential", "explicit"])
def test_non_random_path_does_not_consume_rng_path(path):
    if path == "explicit":
        path = raster_nodes(SHAPE)[::-1]
    rng = np.random.RandomState(3)
    run(rng_path=rng, path=path)
    # an untouched generator gives the same draws as a fresh one
    np.testing.assert_array_equal(
        rng.random_sample(5), np.random.RandomState(3).random_sample(5)
    )


def test_explicit_raster_path_matches_sequential():
    assert_same(run(path="sequential"), run(path=raster_nodes(SHAPE)))


def test_explicit_path_ignores_conditioned_nodes():
    cond = {(0, 0): {"a": 1.0, "b": 11.0}}
    nodes = raster_nodes(SHAPE)
    # nodes[0] is (0, 0), which is fully conditioned
    with_node = run(path=nodes, conditions=cond)
    without_node = run(path=nodes[1:], conditions=cond)
    assert_same(with_node, without_node)


def test_explicit_path_with_missing_node_raises():
    with pytest.raises(ValueError):
        run(path=raster_nodes(SHAPE)[:-1])


def test_explicit_path_with_duplicate_row_raises():
    nodes = raster_nodes(SHAPE)
    with pytest.raises(ValueError):
        run(path=np.vstack([nodes, nodes[:1]]))


def test_cleanup_keeps_conditions_and_joint_values():
    cond = {(2, 3): {"a": 2.0, "b": 21.0}}
    out = run(conditions=cond, post_processing=2, post_processing_factor=2.0)
    assert out["a"][2, 3] == 2.0
    assert out["b"][2, 3] == 21.0  # 10*2 + 1
    assert_joint_ti_values(out["a"], out["b"])


def test_all_false_post_processing_mask_changes_nothing():
    main_only = run(post_processing=0)
    masked = run(
        post_processing=2,
        post_processing_mask=np.zeros(SHAPE, dtype=bool),
    )
    assert_same(main_only, masked)


# LOOKS WRONG: each node "finds the TI cell y minimising the weighted distance", I would expect this to be qualified for a set threshold, because early acceptance as in Direct Sampling takes the first cell at or below it, which need not be the minimiser.

# NOT SETTLED: the distance is given as Σ_k w_k d_k; are the weights w_k normalised to sum to 1 before the result is compared with threshold?
# NOT SETTLED: post_processing_factor divides n_neighbors and may give a non-integer; is it rounded down, up or to nearest, and is there a minimum of 1?
