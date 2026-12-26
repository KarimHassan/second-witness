import numpy as np
import pytest

from gstools.field.base import Field

X = [0.0, 1.0, 2.5, 4.0]
Y = [3.0, -1.0, 0.5, 2.0]


def test_unstructured_returns_one_value_per_point():
    field = Field(dim=2)
    result = field.unstructured([X, Y])
    # 4 (x, y) pairs on an unstructured mesh -> 4 values, not a 4 x 4 grid
    assert np.shape(result) == (4,)


def test_unstructured_sets_mesh_type_and_field_shape():
    field = Field(dim=2)
    field.unstructured([X, Y])
    assert field.mesh_type == "unstructured"
    # 4 points -> shape (4,)
    assert field.field_shape == (4,)


def test_unstructured_stores_positions():
    field = Field(dim=2)
    field.unstructured([X, Y])
    assert len(field.pos) == 2
    np.testing.assert_allclose(field.pos[0], [0.0, 1.0, 2.5, 4.0])
    np.testing.assert_allclose(field.pos[1], [3.0, -1.0, 0.5, 2.0])


def test_unstructured_accepts_pos_keyword():
    field = Field(dim=2)
    result = field.unstructured(pos=[X, Y])
    # 4 points -> 4 values
    assert np.shape(result) == (4,)
    assert field.mesh_type == "unstructured"


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_unstructured_in_several_dimensions(dim):
    pos = [np.arange(5.0) + i for i in range(dim)]
    field = Field(dim=dim)
    result = field.unstructured(pos)
    # 5 points in any dimension -> 5 values
    assert np.shape(result) == (5,)
    assert len(field.pos) == dim


def test_unstructured_stores_returned_field():
    field = Field(dim=2)
    result = field.unstructured([X, Y])
    assert "field" in field.field_names
    np.testing.assert_allclose(field.field, result)


def test_unstructured_after_structured_switches_mesh_type():
    field = Field(dim=2)
    field.structured([[0.0, 1.0, 2.0], [0.0, 1.0]])
    result = field.unstructured([X, Y])
    assert field.mesh_type == "unstructured"
    # the new mesh has 4 points, replacing the earlier 3 x 2 grid
    assert field.field_shape == (4,)
    assert np.shape(result) == (4,)


def test_unstructured_constant_trend_equals_constant_mean_without_normalizer():
    with_mean = Field(dim=2, mean=5.0).unstructured([X, Y])
    with_trend = Field(dim=2, trend=5.0).unstructured([X, Y])
    # documented: without a normalizer, trend behaves equal to mean
    np.testing.assert_allclose(with_trend, with_mean)


def test_unstructured_callable_trend_equals_callable_mean_without_normalizer():
    def drift(x, y):
        return 2.0 * x + y

    with_mean = Field(dim=2, mean=drift).unstructured([X, Y])
    with_trend = Field(dim=2, trend=drift).unstructured([X, Y])
    # documented: without a normalizer, trend behaves equal to mean
    np.testing.assert_allclose(with_trend, with_mean)


# NOT SETTLED: the method only refers to `__call__`, which was not given, so which values a base `Field` generates from positions alone is unstated; what should they be, and which further arguments does `unstructured` accept?
