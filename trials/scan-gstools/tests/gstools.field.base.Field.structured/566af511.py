import numpy as np
import pytest

from gstools.field.base import Field


def make_axes(dim):
    # Unequal lengths (4, 3, 2) expose swapped or flattened axes.
    axes = [
        np.array([0.0, 1.0, 2.5, 4.0]),
        np.array([-1.0, 0.5, 3.0]),
        np.array([10.0, 20.0]),
    ]
    return axes[:dim]


@pytest.mark.parametrize(
    "dim, shape",
    [
        (1, (4,)),  # one axis of 4 points
        (2, (4, 3)),  # 4 x 3 grid
        (3, (4, 3, 2)),  # 4 x 3 x 2 grid
    ],
)
def test_structured_returns_field_on_full_grid(dim, shape):
    field = Field(dim=dim)
    result = field.structured(make_axes(dim))
    assert np.shape(result) == shape


@pytest.mark.parametrize(
    "dim, shape",
    [
        (1, (4,)),  # 4
        (2, (4, 3)),  # 4 x 3
        (3, (4, 3, 2)),  # 4 x 3 x 2
    ],
)
def test_structured_stores_field_with_grid_shape(dim, shape):
    field = Field(dim=dim)
    result = field.structured(make_axes(dim))
    assert "field" in field.field_names
    assert field.field_shape == shape
    np.testing.assert_allclose(field.field, result)


def test_structured_sets_mesh_type():
    field = Field(dim=2)
    field.structured(make_axes(2))
    assert field.mesh_type == "structured"


def test_structured_sets_positions_to_axes():
    field = Field(dim=2)
    x, y = make_axes(2)
    field.structured([x, y])
    assert len(field.pos) == 2  # one entry per dimension
    np.testing.assert_allclose(field.pos[0], x)  # 4 points, unchanged
    np.testing.assert_allclose(field.pos[1], y)  # 3 points, unchanged


def test_structured_matches_call_with_structured_mesh_type():
    via_method = Field(dim=2, mean=2.0)
    via_call = Field(dim=2, mean=2.0)
    result_method = via_method.structured(make_axes(2))
    result_call = via_call(make_axes(2), mesh_type="structured")
    np.testing.assert_allclose(result_method, result_call)
    assert via_method.mesh_type == via_call.mesh_type


def test_structured_after_unstructured_switches_mesh():
    field = Field(dim=2)
    field.unstructured([np.array([0.0, 1.0]), np.array([2.0, 3.0])])
    result = field.structured(make_axes(2))
    assert field.mesh_type == "structured"
    assert np.shape(result) == (4, 3)  # 4 x 3 grid replaces the 2 points
    assert field.field_shape == (4, 3)


# NOT SETTLED: structured only refers to __call__, whose documentation was not given, so which values does a base Field generate on the grid, and how do mean, trend and normalizer enter them?
