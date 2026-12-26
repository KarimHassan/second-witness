import numpy as np
import pytest

from gstools.mps.training_image import Variable


def make(data, **kwargs):
    kwargs.setdefault("categorical", False)
    return Variable("z", np.asarray(data), **kwargs)


def test_d_max_simple_1d_range():
    var = make([1.0, 4.0, 2.0, 9.0])
    # max - min = 9 - 1 = 8
    assert var.d_max == pytest.approx(8.0)


def test_d_max_is_float():
    var = make([1.0, 4.0])
    assert isinstance(var.d_max, float)
    # 4 - 1 = 3
    assert var.d_max == pytest.approx(3.0)


def test_d_max_all_negative_values():
    var = make([-10.0, -3.0, -7.5])
    # -3 - (-10) = 7
    assert var.d_max == pytest.approx(7.0)


def test_d_max_mixed_sign_values():
    var = make([-2.5, 0.0, 6.0])
    # 6 - (-2.5) = 8.5
    assert var.d_max == pytest.approx(8.5)


def test_d_max_2d_array_uses_all_cells():
    var = make([[5.0, 6.0, 7.0], [8.0, -1.0, 12.0]])
    # global: 12 - (-1) = 13
    assert var.d_max == pytest.approx(13.0)


def test_d_max_3d_array():
    var = make(np.arange(24, dtype=float).reshape(2, 3, 4))
    # 23 - 0 = 23
    assert var.d_max == pytest.approx(23.0)


def test_d_max_ignores_nan_cells():
    var = make([[np.nan, 2.0], [11.0, np.nan]])
    # finite cells {2, 11}: 11 - 2 = 9
    assert var.d_max == pytest.approx(9.0)


def test_d_max_integer_data():
    var = make(np.array([3, 17, 5], dtype=np.int64))
    # 17 - 3 = 14
    assert var.d_max == pytest.approx(14.0)


def test_d_max_small_range_with_large_offset():
    var = make([1000000.0, 1000000.25, 1000000.5])
    # 1000000.5 - 1000000.0 = 0.5
    assert var.d_max == pytest.approx(0.5)


@pytest.mark.parametrize("distance", ["l1", "l2", "variation"])
def test_d_max_is_data_range_for_continuous_metrics(distance):
    var = make([2.0, 3.0, 10.0], distance=distance)
    # 10 - 2 = 8
    assert var.d_max == pytest.approx(8.0)


def test_d_max_unaffected_by_mutating_source_array():
    source = np.array([0.0, 1.0, 5.0])
    var = make(source)
    source[2] = 100.0
    # data is copied at construction: 5 - 0 = 5
    assert var.d_max == pytest.approx(5.0)


def test_d_max_preserved_by_replace():
    var = make([4.0, -4.0, 1.0])
    other = var.replace(n_neighbors=4)
    # 4 - (-4) = 8, same data buffer
    assert other.d_max == pytest.approx(8.0)


# NOT SETTLED: d_max is "float or None" but the None case is not defined. Should categorical variables, or data with no finite cells, return None?
