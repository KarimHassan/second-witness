import numpy as np
import pytest

from gstools import Gaussian
from gstools.field.base import Field

X = [0.0, 1.0, 3.0]
Y = [10.0, 20.0]

# Structured grid of X and Y with the first axis varying slowest, so that
# values reshape to (len(X), len(Y)) = (3, 2)
GRID = np.array(
    [
        [0.0, 0.0, 1.0, 1.0, 3.0, 3.0],  # each x repeated len(Y) = 2 times
        [10.0, 20.0, 10.0, 20.0, 10.0, 20.0],  # y cycled len(X) = 3 times
    ]
)


def test_unstructured_positions_and_shape():
    field = Field(dim=2)
    pos = ([0.0, 1.0, 3.0], [10.0, 20.0, 30.0])
    iso_pos, shape = field.pre_pos(pos)
    assert isinstance(iso_pos, np.ndarray)
    # d = 2 directions, n = 3 points
    assert iso_pos.shape == (2, 3)
    np.testing.assert_allclose(iso_pos, [[0, 1, 3], [10, 20, 30]])
    # one value per point: (3,)
    assert tuple(shape) == (3,)


def test_default_mesh_type_is_unstructured():
    field = Field(dim=2)
    field.pre_pos(([0.0, 1.0], [2.0, 3.0]))
    assert field.mesh_type == "unstructured"


def test_one_dimensional_unstructured():
    field = Field(dim=1)
    iso_pos, shape = field.pre_pos((X,))
    # d = 1, n = 3
    assert iso_pos.shape == (1, 3)
    np.testing.assert_allclose(iso_pos, [[0, 1, 3]])
    assert tuple(shape) == (3,)


def test_structured_positions_and_shape():
    field = Field(dim=2)
    iso_pos, shape = field.pre_pos((X, Y), mesh_type="structured")
    # shape = (len(X), len(Y)) = (3, 2)
    assert tuple(shape) == (3, 2)
    # n = 3 * 2 = 6
    assert iso_pos.shape == (2, 6)
    np.testing.assert_allclose(iso_pos, GRID)
    assert field.mesh_type == "structured"


def test_structured_three_dimensional_shape():
    field = Field(dim=3)
    iso_pos, shape = field.pre_pos(
        ([0, 1], [0, 1, 2], [0, 1, 2, 3]), mesh_type="structured"
    )
    # one axis length per direction: (2, 3, 4)
    assert tuple(shape) == (2, 3, 4)
    # n = 2 * 3 * 4 = 24
    assert iso_pos.shape == (3, 24)


def test_isotropic_model_leaves_positions_unchanged():
    field = Field(Gaussian(dim=2, len_scale=5.0))
    iso_pos, _ = field.pre_pos((X, Y), mesh_type="structured")
    # isotropic model: the coordinates are already isotropic
    np.testing.assert_allclose(iso_pos, GRID)


def test_anisotropic_rotated_model_isometrizes_positions():
    model = Gaussian(dim=2, len_scale=5.0, anis=0.5, angles=0.3)
    field = Field(model)
    iso_pos, shape = field.pre_pos((X, Y), mesh_type="structured")
    # the model's own definition of isometrized coordinates, applied to GRID
    np.testing.assert_allclose(iso_pos, model.isometrize(GRID), atol=1e-12)
    assert tuple(shape) == (3, 2)


def test_vector_field_shape():
    field = Field(Gaussian(dim=2), value_type="vector")
    _, shape = field.pre_pos((X, Y), mesh_type="structured")
    # 2 vector components on a 3 x 2 grid: (2, 3, 2)
    assert tuple(shape) == (2, 3, 2)


def test_info_false_returns_two_items():
    field = Field(dim=2)
    result = field.pre_pos((X, X), info=False)
    assert len(result) == 2


def test_info_true_returns_dict_as_third_item():
    field = Field(dim=2)
    result = field.pre_pos((X, X), info=True)
    assert len(result) == 3
    assert isinstance(result[2], dict)


def test_new_positions_delete_stored_fields():
    field = Field(dim=2)
    field.pre_pos((X, X))
    field.post_field(np.array([1.0, 2.0, 3.0]), name="field", process=False)
    field.post_field(np.array([4.0, 5.0, 6.0]), name="other", process=False)
    assert set(field.field_names) == {"field", "other"}
    field.pre_pos((X, [7.0, 8.0, 9.0]))
    assert list(field.field_names) == []


def test_same_positions_keep_stored_fields():
    field = Field(dim=2)
    field.pre_pos((X, X))
    field.post_field(np.array([1.0, 2.0, 3.0]), name="field", process=False)
    field.pre_pos((X, X))
    assert list(field.field_names) == ["field"]
    np.testing.assert_allclose(field["field"], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("mesh_type", ["unstructured", "structured"])
def test_field_shape_matches_returned_shape(mesh_type):
    field = Field(dim=2)
    _, shape = field.pre_pos((X, X), mesh_type=mesh_type)
    # unstructured: 3 points -> (3,); structured: 3 x 3 axes -> (3, 3)
    expected = (3,) if mesh_type == "unstructured" else (3, 3)
    assert tuple(shape) == expected
    assert tuple(field.field_shape) == expected


# NOT SETTLED: `pos` defaults to None but its meaning is not described. Should None reuse the stored positions (and with which mesh_type), or is it an error?
# NOT SETTLED: `info` is only "information about settings". Which keys and values should the returned dict contain, for example to report that stored fields were deleted?
