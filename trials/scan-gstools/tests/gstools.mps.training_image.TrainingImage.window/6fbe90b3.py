import numpy as np
import pytest

import gstools as gs
from gstools.mps.training_image import TrainingImage

Variable = gs.mps.Variable


def _grid():
    # 10 x 12 grid, value at [i, j] = 12 * i + j, so every cell is unique
    return np.arange(120, dtype=float).reshape(10, 12)


def test_window_returns_training_image_with_sliced_shape():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window(np.s_[2:7, 3:11])
    assert isinstance(view, TrainingImage)
    # rows 7 - 2 = 5, columns 11 - 3 = 8
    assert view.shape == (5, 8)
    assert view.ndim == 2
    assert view.multivariate is False


def test_window_data_is_the_requested_region():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window(np.s_[2:7, 3:11])
    # corners: 12*2+3 = 27, 12*6+10 = 82
    assert view.data[0, 0] == 27
    assert view.data[-1, -1] == 82
    np.testing.assert_array_equal(view.data, _grid()[2:7, 3:11])


def test_window_open_ended_slices():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window(np.s_[:4, 5:])
    # rows 4 - 0 = 4, columns 12 - 5 = 7
    assert view.shape == (4, 7)
    np.testing.assert_array_equal(view.data, _grid()[:4, 5:])


def test_window_explicit_unit_step():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window((slice(1, 6, 1), slice(2, 9, 1)))
    # rows 6 - 1 = 5, columns 9 - 2 = 7
    assert view.shape == (5, 7)
    np.testing.assert_array_equal(view.data, _grid()[1:6, 2:9])


def test_window_full_extent():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window(np.s_[:, :])
    assert view.shape == (10, 12)
    np.testing.assert_array_equal(view.data, _grid())


def test_window_shares_data_buffer():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window(np.s_[2:7, 3:11])
    assert np.shares_memory(view.data, ti.data)
    assert np.shares_memory(view.variable().data, ti.variable().data)


def test_window_leaves_parent_unchanged():
    ti = TrainingImage(_grid(), categorical=False)
    d_max_before = ti.variable().d_max
    ti.window(np.s_[2:5, 3:6])
    assert ti.shape == (10, 12)
    assert ti.variable().d_max == d_max_before
    np.testing.assert_array_equal(ti.data, _grid())


@pytest.mark.parametrize("slices", [slice(3, 9), (slice(3, 9),)])
def test_window_1d(slices):
    ti = TrainingImage(np.arange(15, dtype=float), categorical=False)
    view = ti.window(slices)
    # 9 - 3 = 6 values: 3..8
    assert view.shape == (6,)
    assert view.ndim == 1
    np.testing.assert_array_equal(view.data, [3, 4, 5, 6, 7, 8])
    assert np.shares_memory(view.data, ti.data)


def test_window_3d():
    data = np.arange(210, dtype=float).reshape(5, 6, 7)
    ti = TrainingImage(data, categorical=False)
    view = ti.window(np.s_[1:4, 2:6, 3:5])
    # 4-1 = 3, 6-2 = 4, 5-3 = 2
    assert view.shape == (3, 4, 2)
    assert view.ndim == 3
    np.testing.assert_array_equal(view.data, data[1:4, 2:6, 3:5])


def test_window_of_window():
    ti = TrainingImage(_grid(), categorical=False)
    view = ti.window(np.s_[2:9, 3:11]).window(np.s_[1:4, 2:5])
    # rows 2+1 = 3 to 2+4 = 6, columns 3+2 = 5 to 3+5 = 8
    assert view.shape == (3, 3)
    np.testing.assert_array_equal(view.data, _grid()[3:6, 5:8])
    assert np.shares_memory(view.data, ti.data)


@pytest.mark.parametrize("distance", ["l1", "l2", "variation"])
def test_window_keeps_continuous_settings(distance):
    ti = TrainingImage(
        _grid(),
        categorical=False,
        distance=distance,
        n_neighbors=7,
        max_radius=4.5,
        distance_power=1.5,
        cond_weight=3.0,
    )
    view = ti.window(np.s_[2:7, 3:11])
    assert view.categorical is False
    assert view.distance_type == ti.distance_type
    assert view.distance_power == 1.5
    assert view.variable().n_neighbors == 7
    assert view.variable().max_radius == 4.5
    assert view.variable().cond_weight == 3.0
    assert view.variable().name == "field"


def test_window_keeps_categorical_penalty_matrix():
    data = (np.arange(64) % 3).reshape(8, 8)
    penalty = np.array([[0.0, 0.2, 1.0], [0.2, 0.0, 0.5], [1.0, 0.5, 0.0]])
    ti = TrainingImage(data, penalty_matrix=penalty)
    view = ti.window(np.s_[1:6, 2:7])
    assert view.categorical is True
    np.testing.assert_array_equal(
        view.variable().penalty_matrix, ti.variable().penalty_matrix
    )


@pytest.mark.parametrize("distance", ["l1", "l2", "variation"])
def test_window_d_max_is_recomputed_from_sliced_data(distance):
    data = _grid() ** 2
    ti = TrainingImage(data, categorical=False, distance=distance)
    view = ti.window(np.s_[1:4, 2:5])
    # reference: a new TI built from a copy of exactly the same region
    fresh = TrainingImage(
        data[1:4, 2:5].copy(), categorical=False, distance=distance
    )
    assert view.variable().d_max == pytest.approx(fresh.variable().d_max)


def test_window_has_nan_reflects_region():
    data = _grid()
    data[0, 0] = np.nan
    ti = TrainingImage(data, categorical=False)
    assert ti.window(np.s_[2:7, 3:11]).has_nan is False
    assert ti.window(np.s_[0:4, 0:4]).has_nan is True


def test_window_multivariate():
    a = _grid()
    b = _grid() ** 2
    ti = TrainingImage(
        [
            Variable("b", b, categorical=False, distance="l2", n_neighbors=5),
            Variable("a", a, categorical=False, n_neighbors=9),
        ]
    )
    view = ti.window(np.s_[2:7, 3:11])
    assert view.multivariate is True
    assert view.data is None
    # rows 7 - 2 = 5, columns 11 - 3 = 8
    assert view.shape == (5, 8)
    assert [v.name for v in view.variables] == ["b", "a"]
    # two unweighted variables: 1/2 each
    assert view.weights == pytest.approx({"b": 0.5, "a": 0.5})
    assert view.variable("b").n_neighbors == 5
    assert view.variable("a").n_neighbors == 9
    assert view.variable("b").distance_type == ti.variable("b").distance_type
    for name, full in (("a", a), ("b", b)):
        np.testing.assert_array_equal(view.variable(name).data, full[2:7, 3:11])
        assert np.shares_memory(
            view.variable(name).data, ti.variable(name).data
        )


def test_window_multivariate_d_max_per_variable():
    a = _grid()
    b = _grid() ** 2
    ti = TrainingImage(
        [
            Variable("a", a, categorical=False),
            Variable("b", b, categorical=False),
        ]
    )
    view = ti.window(np.s_[1:4, 2:5])
    for name, full in (("a", a), ("b", b)):
        fresh = Variable(name, full[1:4, 2:5].copy(), categorical=False)
        fresh_ti = TrainingImage(fresh)
        assert view.variable(name).d_max == pytest.approx(
            fresh_ti.variable().d_max
        )


def test_window_keeps_unequal_weights():
    ti = TrainingImage(
        [
            Variable("a", _grid(), categorical=False, weight=1.0),
            Variable("b", _grid(), categorical=False, weight=3.0),
        ]
    )
    view = ti.window(np.s_[2:7, 3:11])
    # normalized: 1/(1+3) = 0.25, 3/(1+3) = 0.75
    assert view.weights == pytest.approx({"a": 0.25, "b": 0.75})


# NOT SETTLED: whether negative slice bounds such as slice(-4, None) count as "in-bounds"; should window accept them with NumPy meaning or reject them?
